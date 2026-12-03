local LrTasks=import 'LrTasks'
local LrFunctionContext=import 'LrFunctionContext'
local LrBinding=import 'LrBinding'
local LrView=import 'LrView'
local LrDialogs=import 'LrDialogs'
local LrDate=import 'LrDate'
local LrFileUtils=import 'LrFileUtils'
local LrApplication=import 'LrApplication'
local LrApplicationView=import 'LrApplicationView'
local LrDevelopController=import 'LrDevelopController'
local root=dofile(_PLUGIN.path..'/Root.lua')
local function read(p) local f=io.open(p,'r'); if not f then return nil end; local s=f:read('*a'); f:close(); return s end
local function quote(s) return "'"..s:gsub("'","'\\''").."'" end
local function enterDevelop()
  if LrApplicationView.getCurrentModuleName()=='develop' then return end
  LrApplicationView.switchToModule('develop')
  for attempt=1,50 do
    if LrApplicationView.getCurrentModuleName()=='develop' then return end
    LrTasks.sleep(.1)
  end
  assert(LrApplicationView.getCurrentModuleName()=='develop','Lightroom did not enter Develop')
end
local function log(s) local f=io.open(root..'/run/ui.log','a'); if f then f:write(tostring(s)..'\n'); f:close() end end
-- Native Subject is a storage template, not the SAM preview. Leaving the
-- masking tool suppresses its overlay without toggling the user's preference.
local function hideNativeOverlay()
  if LrApplicationView.getCurrentModuleName()=='develop' and LrDevelopController.getSelectedTool()=='masking' then
    LrDevelopController.selectTool('loupe')
    log('Hid native masking overlay while awaiting SAM result')
  end
end
-- Keep technical diagnostics in the worker log, not in the progress display.
local function displayStatus(msg)
  if msg=='Building confidence-adaptive trimap' then return 'Analyzing mask boundaries…' end
  if msg=='Preparing image and encoding' then return 'Preparing image…' end
  if msg=='Encoding lossless JPEG XL and ACR' then return 'Saving mask data…' end
  if msg=='Combining mask regions' then return 'Combining regions…' end
  if msg=='Refining uncertain regions' then return 'Refining mask…' end
  if msg=='Decoding full-resolution image' then return 'Preparing full-resolution image…' end
  if msg=='Loading tiled ViTMatte Small' or msg=='Loading ViTMatte Base' then return 'Loading refinement model…' end
  local i,n=msg:match('^ViTMatte Small tile (%d+)/(%d+)$')
  if i then return 'Refining tiles '..i..'/'..n end
  local a,b=msg:match('^Segmenting (%d+)/(%d+):')
  if a then return 'Segmenting regions '..a..'/'..b end
  return msg
end
LrTasks.startAsyncTask(function()
  LrFunctionContext.callWithContext('MaskMLX',function(ctx)
    LrDialogs.attachErrorDialogToFunctionContext(ctx)
    local p=LrBinding.makePropertyTable(ctx); local f=LrView.osFactory(); local bind=LrView.bind
    local cat=LrApplication.activeCatalog(); local photo=cat:getTargetPhoto(); local path=photo and photo:getRawMetadata('path') or ''
    local format=photo and photo:getRawMetadata('fileFormat') or ''
    local virtual=photo and photo:getRawMetadata('isVirtualCopy')
    local ext=path:lower():match('%.([^%. /]+)$') or ''
    local rendered=ext=='jpg' or ext=='jpeg' or ext=='tif' or ext=='tiff' or ext=='png'
    local allowed=path~='' and (rendered or format=='RAW' or ext=='dng') and not virtual and #cat:getTargetPhotos()==1 and not path:match('[\r\n]')
    local legacy=false
    local temporaryID=nil; local temporaryName=nil
    local open=true; local pending=nil; local saving=false; local started=0; local contents; local apply=false; local promptName=''
    local timing
    local jobMarker
    local preparing=false
    local lastOutcome
    local function cancelRequest()
      if jobMarker then
        local marker=jobMarker
        jobMarker=nil
        if read(marker)~=nil then
          local ok,err=LrTasks.pcall(function() LrFileUtils.delete(marker) end)
          if not ok or read(marker)~=nil then log('Could not remove request marker: '..tostring(err)) end
        end
      end
    end
    local quick=false
    local marker=read(root..'/run/quick-request.txt')
    if marker then
      LrTasks.execute('/bin/rm -f '..quote(root..'/run/quick-request.txt'))
      local epoch=tonumber(marker); quick=epoch and math.abs(os.time()-epoch)<10 or false
    end
    local savedQuality=read(root..'/run/quality.txt')
    p.quality=(savedQuality=='hd' or savedQuality=='base') and savedQuality or 'fast'
    local savedResolution=tonumber(read(root..'/run/resolution.txt'))
    p.resolution=(savedResolution and savedResolution>=20 and savedResolution<=100) and math.floor(savedResolution+.5) or 100
    p.resolutionLabel=tostring(p.resolution)..'%'
    p.hdResolution=p.quality=='hd'; p.canScale=false
    local function qualityLabel()
      return p.quality=='hd' and ('HD '..p.resolutionLabel) or (p.quality=='base' and 'Base' or 'Fast')
    end
    p:addObserver('resolution',function()
      p.resolutionLabel=tostring(math.floor(p.resolution+.5))..'%'
      local file=io.open(root..'/run/resolution.txt','w')
      if file then file:write(tostring(math.floor(p.resolution+.5))); file:close() end
    end)
    p:addObserver('quality',function()
      p.hdResolution=p.quality=='hd'; p.canScale=p.ready and p.hdResolution
      local file=io.open(root..'/run/quality.txt','w')
      if file then file:write(p.quality); file:close() end
    end)
    p.prompt=''; p.fullStatus='Checking model…'; p.status='Checking model…'; p.canStart=false; p.canStop=false; p.modelAction='Start model'; p.canToggle=false; p.controlling=false; p.ready=false; p.canGenerate=false
    local function refresh()
      local s=read(root..'/run/status.txt') or 'OFFLINE\nModel not running'; local state,msg=s:match('^([^\n]+)\n(.*)$'); state=state or 'ERROR'; msg=msg or 'Invalid status'
      local stopRequest=read(root..'/run/stop-request.txt')
      local workerPID=read(root..'/run/pid')
      if stopRequest and workerPID and tonumber(stopRequest)==tonumber(workerPID) and state~='OFFLINE' then
        state='STOPPING'; msg='Stopping model…'
      end
      if pending then
        local r=read(root..'/run/result.txt') or ''; local token,kind,message=r:match('^([^\n]+)\n([^\n]+)\n(.*)$')
        if token==pending then
          cancelRequest()
          pending=nil; msg=message
          lastOutcome=kind~='OK' and message or nil
          if kind~='OK' and temporaryID then LrDialogs.message('MaskMLX',message..' — a neutral native Subject mask may remain; remove it manually if unwanted.','warning') end
          if kind=='OK' then
            timing.ready=LrDate.currentTime()
            apply=true; p.status='Loading mask into Lightroom…'; log('Closing dialog to apply '..promptName); LrDialogs.stopModalWithResult(contents,'ok'); return
          end
        elseif state=='PICKING' then started=os.time()
        elseif state=='ERROR' or state=='OFFLINE' or os.time()-started>180 then cancelRequest(); pending=nil; msg='Job interrupted or timed out'; lastOutcome=msg
        elseif state=='READY' then msg=saving and 'Saving current Lightroom edits…' or 'Submitting request…' end
      end
      if not pending and state=='READY' and lastOutcome then
        msg=lastOutcome
      elseif quick and not pending and state=='READY' and not msg:match('^No matching') and not msg:match('^Job failed') then
        msg='Model ready • '..qualityLabel()..' • Return to generate'
      end
      if not allowed then msg='Select one local image, JPEG, TIFF or PNG (not a virtual copy).' end
      msg=displayStatus(msg)
      p.fullStatus=msg
      if quick then
        if not allowed then msg='Select one local image'
        elseif msg:match('^Model ready') then msg='Ready · '..qualityLabel()..' · Return'
        elseif msg:match('^Saving current') then msg='Saving edits…'
        elseif state=='PICKING' then msg='Select matches in preview…'
        elseif msg:lower():match('cancelled') then msg='Cancelled — no SAM mask applied'
        elseif msg:match('^No matching') then msg='No match — hover for details'
        elseif msg:match('^Job failed') then msg='Failed — hover for details'
        elseif #msg>58 then msg=msg:sub(1,55)..'...'
        end
      end
      local idle=not pending and not preparing and not p.controlling and not read(root..'/run/job.txt')
      p.status=msg; p.canStart=idle and (state=='OFFLINE' or state=='ERROR'); p.canStop=idle and (state=='READY' or state=='LOADING'); p.modelAction=(state=='OFFLINE' or state=='ERROR') and 'Start model' or 'Stop model'; p.canToggle=p.canStart or p.canStop; p.ready=state=='READY' and idle and allowed; p.canScale=p.ready and p.hdResolution; p.canGenerate=p.ready and p.prompt:match('%S')~=nil
    end
    p:addObserver('prompt',function() lastOutcome=nil; p.canGenerate=p.ready and p.prompt:match('%S')~=nil end)
    local function control(action)
      if p.controlling then return end
      p.controlling=true; p.canToggle=false; p.canStart=false; p.canStop=false; p.canGenerate=false; p.canScale=false
      LrTasks.startAsyncTask(function()
        p.status=action=='start' and 'Starting model…' or 'Stopping model…'
        local code=LrTasks.execute('/bin/bash '..quote(root..'/control.sh')..' '..action)
        p.controlling=false; refresh()
        if code~=0 then p.status='Control failed: '..tostring(code) end
      end)
    end
    local function generate()
      if not p.canGenerate then return end
      local pid=tonumber(read(root..'/run/pid'))
      if not pid or pid~=tonumber(read(root..'/run/request-worker.txt')) then
        LrDialogs.message('MaskMLX','Stop and start the model to load the updated request handling.')
        return
      end
      temporaryID=nil; temporaryName=nil; lastOutcome=nil
      local quality=p.quality
      local resolution=quality=='hd' and math.floor(p.resolution+.5) or 100
      if resolution<100 and pid~=tonumber(read(root..'/run/resolution-worker.txt')) then
        LrDialogs.message('MaskMLX','Stop and start the model to enable processing resolution.')
        return
      end
      timing={started=LrDate.currentTime(),quality=quality,resolution=resolution}
      local prompt=p.prompt:gsub('[\r\n]',' '); promptName='SAM: '..prompt; pending=tostring(os.time())..'-'..tostring(math.random(100000,999999)); started=os.time()
      local requestToken=pending
      preparing=true
      local function requireActive()
        local selected=cat:getTargetPhoto()
        assert(open and pending==requestToken,'Mask request cancelled')
        assert(selected and selected:getRawMetadata('path')==path and #cat:getTargetPhotos()==1,'Photo selection changed')
      end
      refresh()
      LrTasks.startAsyncTask(function()
        local ok,err=LrTasks.pcall(function()
          requireActive()
          local current=cat:getTargetPhoto()
          -- Snapshot the current catalog state before writing external metadata.
          local names={}; local count=0; local oldIDs={}
          local backupLog=root..'/run/backup-'..requestToken..'.log'
          local backupCode=LrTasks.execute(quote(root..'/.venv/bin/python')..' '..quote(root..'/photo_support.py')..' backup '..quote(path)..' '..quote(requestToken)..' > '..quote(backupLog)..' 2>&1')
          local backupDetail=read(backupLog)
          if backupCode~=0 then
            local detail=(backupDetail or ''):gsub('%s+$','')
            log('Metadata backup failed: '..detail)
            error('Cannot safely back up image metadata; no mask created'..(detail~='' and (': '..detail:sub(1,500)) or (' (exit '..tostring(backupCode)..')')),0)
          end
          LrTasks.pcall(function() LrFileUtils.delete(backupLog) end)
          requireActive()
          enterDevelop()
          requireActive()
          LrDevelopController.goToMasking()
          requireActive()
          for _,v in pairs(LrDevelopController.getAllMasks() or {}) do names[v.Name]=true; oldIDs[v.ID]=true; count=count+1 end
          if not legacy then
            saving=true; p.status='Preparing mask template (not SAM preview)…'
            requireActive()
            LrDevelopController.createNewMask('aiSelection','subject')
            for attempt=1,80 do
              requireActive()
              local added={}
              for _,v in pairs(LrDevelopController.getAllMasks() or {}) do if not oldIDs[v.ID] then added[#added+1]=v end end
              if #added==1 then temporaryID=added[1].ID; temporaryName=added[1].Name; break end
              assert(#added<=1,'Unexpected multiple new masks; no injection')
              LrTasks.sleep(.25)
            end
            assert(temporaryID and temporaryName and not names[temporaryName] and not temporaryName:match('[\r\n]'),'Native template could not be identified uniquely')
            count=count+1
            log('Prepared native template '..temporaryName..' ('..temporaryID..')')
          end
          local base=promptName; local suffix=2
          while names[promptName] do promptName=base..' ('..tostring(suffix)..')'; suffix=suffix+1 end
          saving=true; p.status='Saving current Lightroom edits…'
          log('Saving catalog metadata before append; existing masks '..tostring(count))
          assert(type(current.saveMetadata)=='function','Lightroom saveMetadata unavailable')
          for attempt=1,2 do
            requireActive()
            local marker=assert(io.open(root..'/run/confirm-request.txt','w')); marker:write('save'); marker:close()
            current:saveMetadata()
            if not temporaryName then break end
            local probe=quote(root..'/.venv/bin/python')..' '..quote(root..'/wait_for_template.py')..' '..quote(path)
              ..' '..tostring(count)..' '..quote(temporaryName)..' '..(attempt==1 and '2' or '8')
            if LrTasks.execute(probe)==0 then break end
            assert(attempt<2,'Lightroom did not save the new Subject mask and its raster in time')
          end
          requireActive()
          hideNativeOverlay()
          requireActive()
          saving=false; log('Saved metadata; submitting '..promptName)
          assert(not read(root..'/run/job.txt'),'Another request is already queued')
          jobMarker=root..'/research/transactions/'..requestToken..'/job-open'
          local marker=assert(io.open(jobMarker,'w')); assert(marker:close())
          local tmp=root..'/run/job-'..requestToken..'.tmp'
          local file=assert(io.open(tmp,'w'))
          assert(file:write(path..'\n'..prompt..'\n'..requestToken..'\n'..quality..'\n'..promptName..'\n'..tostring(count)..'\n'..(temporaryName or '')..(quick and '\npick-v2' or '\njob-v2')..(resolution<100 and ('\n'..tostring(resolution)) or '')))
          assert(file:close())
          timing.submitted=LrDate.currentTime()
          assert(LrTasks.execute('/bin/mv -f '..quote(tmp)..' '..quote(root..'/run/job.txt'))==0,'Could not submit job')
        end)
        preparing=false; saving=false
        if not ok then
          cancelRequest()
          if pending==requestToken then pending=nil end
          local message=tostring(err)..(temporaryID and ' — a neutral native Subject mask may remain.' or '')
          log('Request preparation ended: '..message)
          lastOutcome=message
          if open then
            local hidden,hideError=LrTasks.pcall(hideNativeOverlay)
            if not hidden then log('Could not hide native overlay: '..tostring(hideError)) end
            LrDialogs.message('MaskMLX',message,'critical')
          end
        end
      end)
    end
    if quick then
      local photoLabel=path:match('([^/]+)$') or 'No photo selected'
      if photo and #cat:getTargetPhotos()>1 then photoLabel='Multiple photos selected' end
      contents=f:column{bind_to_object=p,spacing=7,fill_horizontal=1,
        f:static_text{title=photoLabel,tooltip=photoLabel,width_in_chars=25,fill_horizontal=1,height_in_lines=1},
        f:row{spacing=6,fill_horizontal=1,
          f:edit_field{value=bind'prompt',enabled=bind'ready',width_in_chars=25,fill_horizontal=1,immediate=true},
          f:push_button{title='Generate mask',width=116,enabled=bind'canGenerate',action=generate}
        },
        f:row{spacing=6,fill_horizontal=1,visible=bind'hdResolution',
          f:static_text{title='HD resolution',font='<system/small>'},
          f:slider{value=bind'resolution',min=20,max=100,integral=true,enabled=bind'canScale',fill_horizontal=1},
          f:static_text{title=bind'resolutionLabel',width_in_chars=5,alignment='right'}
        },
        f:row{spacing=6,fill_horizontal=1,
          f:static_text{title=bind'status',width_in_chars=25,fill_horizontal=1,height_in_lines=1,tooltip=bind'fullStatus',font='<system/small>'},
          f:push_button{title=bind'modelAction',width=116,enabled=bind'canToggle',action=function() if p.canStart then control('start') elseif p.canStop then control('stop') end end}
        }
      }
    else
    contents=f:column{bind_to_object=p,spacing=f:control_spacing(),
      f:static_text{title='SAM 3 MLX • Experimental pixel injection'},
      f:row{f:push_button{title='Start model',enabled=bind'canStart',action=function() control('start') end},f:push_button{title='Stop model',enabled=bind'canStop',action=function() control('stop') end}},
      f:row{f:static_text{title='Mask quality'},f:popup_menu{value=bind'quality',enabled=bind'ready',items={{title='Fast — SAM 3',value='fast'},{title='HD — Tiled ViTMatte Small',value='hd'},{title='Compare — ViTMatte Base',value='base'}}}},
      f:row{spacing=8,fill_horizontal=1,
        f:static_text{title='HD processing resolution'},
        f:slider{value=bind'resolution',min=20,max=100,integral=true,enabled=bind'canScale',fill_horizontal=1,width=200},
        f:static_text{title=bind'resolutionLabel',width_in_chars=5,alignment='right'}
      },
      f:static_text{title='20%–100% of image width and height. Lower is faster; 100% retains native HD detail.',width_in_chars=55,height_in_lines=2,font='<system/small>'},
      f:static_text{title=allowed and 'Local image selected • experimental metadata writes' or 'Select one local RAW, JPEG, TIFF or PNG (not a virtual copy).'},
      f:edit_field{value=bind'prompt',enabled=bind'ready',width_in_chars=48,immediate=true},
      f:push_button{title='Generate mask',enabled=bind'canGenerate',action=generate},
      f:static_text{title=bind'status',width_in_chars=55,height_in_lines=4},
      f:static_text{title='On success, MaskMLX automatically opens the mask in Develop.',width_in_chars=55,height_in_lines=2}
    }
    end
    -- An older selected mask must not look like a preview of a new prompt.
    if allowed then hideNativeOverlay() end
    refresh(); LrTasks.startAsyncTask(function() while open do refresh(); LrTasks.sleep(.25) end end)
    LrDialogs.presentModalDialog{title=quick and 'MaskMLX Quick Prompt' or 'MaskMLX — Local SAM 3', actionVerb=quick and 'Cancel' or 'Close', cancelVerb=quick and '< exclude >' or '<exclude>', contents=contents}; open=false
    cancelRequest()
    if apply then
      local ok,err=LrTasks.pcall(function()
        assert(cat:getTargetPhoto():getRawMetadata('path')==path and #cat:getTargetPhotos()==1,'Selection changed; mask not loaded.')
        log('Reading metadata in current module; no Library switch')
        local marker=assert(io.open(root..'/run/confirm-request.txt','w')); marker:write('confirm'); marker:close()
        log('Calling photo:readMetadata()'); local r=photo:readMetadata(); log('readMetadata returned '..tostring(r))
        enterDevelop()
        LrDevelopController.goToMasking()
        local found
        for attempt=1,20 do
          local masks=LrDevelopController.getAllMasks()
          for _,v in pairs(masks or {}) do if v.Name==promptName then found=v.ID; break end end
          if found then break end
          LrTasks.sleep(.25)
        end
        assert(found,'Mask not found in Lightroom after metadata reload')
        LrDevelopController.selectMask(found)
        local selected=LrDate.currentTime()
        log('Loaded and selected '..promptName..' '..found)
        log(string.format('Benchmark quality=%s total=%.3fs prepare=%.3fs worker_wait=%.3fs reload=%.3fs resolution=%d%%',
          timing.quality,selected-timing.started,timing.submitted-timing.started,
          timing.ready-timing.submitted,selected-timing.ready,timing.resolution))
        LrDialogs.showBezel('MaskMLX: '..promptName,2)

      end)
      if not ok then log('Auto load error: '..tostring(err)); LrDialogs.message('MaskMLX: mask encoded, auto-load failed',tostring(err)..' — use Metadata > Read Metadata from File.','warning') end
    end
  end)
end)
