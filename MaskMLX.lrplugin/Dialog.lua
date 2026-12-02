local LrTasks=import 'LrTasks'
local LrFunctionContext=import 'LrFunctionContext'
local LrBinding=import 'LrBinding'
local LrView=import 'LrView'
local LrDialogs=import 'LrDialogs'
local LrApplication=import 'LrApplication'
local LrApplicationView=import 'LrApplicationView'
local LrDevelopController=import 'LrDevelopController'
local root=dofile(_PLUGIN.path..'/Root.lua')
local function read(p) local f=io.open(p,'r'); if not f then return nil end; local s=f:read('*a'); f:close(); return s end
local function quote(s) return "'"..s:gsub("'","'\\''").."'" end
local function log(s) local f=io.open(root..'/run/ui.log','a'); if f then f:write(tostring(s)..'\n'); f:close() end end
-- Keep technical diagnostics in the worker log, not in the progress display.
local function displayStatus(msg)
  if msg=='Checking background for missed people' then return 'Checking selection coverage…' end
  if msg:match('^Protecting subject') then return 'Refining region coverage…' end
  if msg=='Detecting hair detail for trimap' then return 'Analyzing fine details…' end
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
    local allowed=path~='' and (rendered or (format=='RAW' and ext~='dng')) and not virtual and #cat:getTargetPhotos()==1 and not path:match('[\r\n]')
    local legacy=false
    local temporaryID=nil; local temporaryName=nil
    local open=true; local pending=nil; local saving=false; local started=0; local contents; local apply=false; local promptName=''
    local quick=false
    local marker=read(root..'/run/quick-request.txt')
    if marker then
      LrTasks.execute('/bin/rm -f '..quote(root..'/run/quick-request.txt'))
      local epoch=tonumber(marker); quick=epoch and math.abs(os.time()-epoch)<10 or false
    end
    local savedQuality=read(root..'/run/quality.txt')
    p.quality=(savedQuality=='hd' or savedQuality=='base') and savedQuality or 'fast'
    p:addObserver('quality',function()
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
          pending=nil; msg=message
          if kind~='OK' and temporaryID then LrDialogs.message('MaskMLX',message..' — a neutral native Subject mask may remain; remove it manually if unwanted.','warning') end
          if kind=='OK' then apply=true; p.status='Loading mask into Lightroom…'; log('Closing dialog to apply '..promptName); LrDialogs.stopModalWithResult(contents,'ok'); return end
        elseif state=='ERROR' or state=='OFFLINE' or os.time()-started>180 then pending=nil; msg='Job interrupted or timed out'
        elseif state=='READY' then msg=saving and 'Saving current Lightroom edits…' or 'Submitting request…' end
      end
      if quick and not pending and state=='READY' and not msg:match('^No matching') and not msg:match('^Job failed') then msg='Model ready • '..(p.quality=='hd' and 'HD Tiled' or (p.quality=='base' and 'Base' or 'Fast'))..' • Return to generate' end
      if not allowed then msg='Select one local image, JPEG, TIFF or PNG (not a virtual copy).' end
      msg=displayStatus(msg)
      p.fullStatus=msg
      if quick then
        if not allowed then msg='Select one local image'
        elseif msg:match('^Model ready') then msg='Ready · '..(p.quality=='hd' and 'HD Tiled' or (p.quality=='base' and 'Base' or 'Fast'))..' · Return'
        elseif msg:match('^Saving current') then msg='Saving edits…'
        elseif msg:match('^No matching') then msg='No match — hover for details'
        elseif msg:match('^Job failed') then msg='Failed — hover for details'
        elseif #msg>58 then msg=msg:sub(1,55)..'...'
        end
      end
      p.status=msg; p.canStart=not p.controlling and not pending and (state=='OFFLINE' or state=='ERROR'); p.canStop=not p.controlling and not pending and (state=='READY' or state=='LOADING'); p.modelAction=(state=='OFFLINE' or state=='ERROR') and 'Start model' or 'Stop model'; p.canToggle=p.canStart or p.canStop; p.ready=state=='READY' and not pending and not p.controlling and allowed; p.canGenerate=p.ready and p.prompt:match('%S')~=nil
    end
    p:addObserver('prompt',function() p.canGenerate=p.ready and p.prompt:match('%S')~=nil end)
    local function control(action)
      if p.controlling then return end
      p.controlling=true; p.canToggle=false; p.canStart=false; p.canStop=false; p.canGenerate=false
      LrTasks.startAsyncTask(function()
        p.status=action=='start' and 'Starting model…' or 'Stopping model…'
        local code=LrTasks.execute('/bin/bash '..quote(root..'/control.sh')..' '..action)
        p.controlling=false; refresh()
        if code~=0 then p.status='Control failed: '..tostring(code) end
      end)
    end
    local function generate()
      if not p.canGenerate then return end
      temporaryID=nil; temporaryName=nil
      local quality=p.quality; local prompt=p.prompt:gsub('[\r\n]',' '); promptName='SAM: '..prompt; pending=tostring(os.time())..'-'..tostring(math.random(100000,999999)); started=os.time(); refresh()
      LrTasks.startAsyncTask(function()
        local ok,err=LrTasks.pcall(function()
          local current=cat:getTargetPhoto(); assert(current and current:getRawMetadata('path')==path and #cat:getTargetPhotos()==1,'Select only the original photo.')
          -- Snapshot the current catalog state before writing external metadata.
          local names={}; local count=0; local oldIDs={}
          assert(LrTasks.execute(quote(root..'/.venv/bin/python')..' '..quote(root..'/photo_support.py')..' backup '..quote(path)..' '..quote(pending))==0,'Cannot safely back up image metadata; no mask created')
          if LrApplicationView.getCurrentModuleName()~='develop' then LrApplicationView.switchToModule('develop'); LrTasks.sleep(.5) end
          for _,v in pairs(LrDevelopController.getAllMasks() or {}) do names[v.Name]=true; oldIDs[v.ID]=true; count=count+1 end
          if not legacy then
            saving=true; p.status='Preparing mask template…'
            LrDevelopController.goToMasking(); LrTasks.sleep(.3)
            LrDevelopController.createNewMask('aiSelection','subject')
            for attempt=1,80 do
              local added={}
              for _,v in pairs(LrDevelopController.getAllMasks() or {}) do if not oldIDs[v.ID] then added[#added+1]=v end end
              if #added==1 then temporaryID=added[1].ID; temporaryName=added[1].Name; break end
              assert(#added<=1,'Unexpected multiple new masks; no injection')
              LrTasks.sleep(.25)
            end
            assert(temporaryID and temporaryName and not names[temporaryName] and not temporaryName:match('[\r\n]'),'Native template could not be identified uniquely')
            count=count+1
            LrTasks.sleep(2.0)
            log('Prepared native template '..temporaryName..' ('..temporaryID..')')
          end
          local base=promptName; local suffix=2
          while names[promptName] do promptName=base..' ('..tostring(suffix)..')'; suffix=suffix+1 end
          saving=true; p.status='Saving current Lightroom edits…'
          log('Saving catalog metadata before append; existing masks '..tostring(count))
          local marker=assert(io.open(root..'/run/confirm-request.txt','w')); marker:write('save'); marker:close()
          assert(type(current.saveMetadata)=='function','Lightroom saveMetadata unavailable')
          current:saveMetadata()
          LrTasks.sleep(1.0)
          saving=false; log('Saved metadata; submitting '..promptName)
          local tmp=root..'/run/job.tmp'; local file=assert(io.open(tmp,'w')); file:write(path..'\n'..prompt..'\n'..pending..'\n'..quality..'\n'..promptName..'\n'..tostring(count)..'\n'..(temporaryName or '')); file:close(); assert(LrTasks.execute('/bin/mv -f '..quote(tmp)..' '..quote(root..'/run/job.txt'))==0,'Could not submit job')
        end)
        if not ok then saving=false; pending=nil; LrDialogs.message('MaskMLX',tostring(err)..(temporaryID and ' — a neutral native Subject mask may remain.' or ''),'critical') end
      end)
    end
    if quick then
      contents=f:column{bind_to_object=p,spacing=7,fill_horizontal=1,
        f:row{spacing=6,fill_horizontal=1,
          f:edit_field{value=bind'prompt',enabled=bind'ready',width_in_chars=25,fill_horizontal=1,immediate=true},
          f:push_button{title='Generate mask',width=116,enabled=bind'canGenerate',action=generate}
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
      f:static_text{title=allowed and 'Local image selected • experimental metadata writes' or 'Select one local RAW, JPEG, TIFF or PNG (not DNG or virtual copy).'},
      f:edit_field{value=bind'prompt',enabled=bind'ready',width_in_chars=48,immediate=true},
      f:push_button{title='Generate mask',enabled=bind'canGenerate',action=generate},
      f:static_text{title=bind'status',width_in_chars=55,height_in_lines=4},
      f:static_text{title='On success, MaskMLX automatically opens the mask in Develop.',width_in_chars=55,height_in_lines=2}
    }
    end
    refresh(); LrTasks.startAsyncTask(function() while open do refresh(); LrTasks.sleep(.25) end end)
    LrDialogs.presentModalDialog{title=quick and 'MaskMLX Quick Prompt' or 'MaskMLX — Local SAM 3', actionVerb=quick and 'Cancel' or 'Close', cancelVerb=quick and '< exclude >' or '<exclude>', contents=contents}; open=false
    if apply then
      local ok,err=LrTasks.pcall(function()
        assert(cat:getTargetPhoto():getRawMetadata('path')==path and #cat:getTargetPhotos()==1,'Selection changed; mask not loaded.')
        log('Reading metadata in current module; no Library switch')
        local marker=assert(io.open(root..'/run/confirm-request.txt','w')); marker:write('confirm'); marker:close()
        log('Calling photo:readMetadata()'); local r=photo:readMetadata(); log('readMetadata returned '..tostring(r))
        LrTasks.sleep(.7); if LrApplicationView.getCurrentModuleName()~='develop' then LrApplicationView.switchToModule('develop'); LrTasks.sleep(.7) end
        LrDevelopController.goToMasking(); LrTasks.sleep(.4)
        local found
        for attempt=1,20 do
          local masks=LrDevelopController.getAllMasks()
          for _,v in pairs(masks or {}) do if v.Name==promptName then found=v.ID; break end end
          if found then break end
          LrTasks.sleep(.25)
        end
        assert(found,'Mask not found in Lightroom after metadata reload')
        LrDevelopController.selectMask(found); log('Loaded and selected '..promptName..' '..found)
        LrDialogs.showBezel('MaskMLX: '..promptName,2)

      end)
      if not ok then log('Auto load error: '..tostring(err)); LrDialogs.message('MaskMLX: mask encoded, auto-load failed',tostring(err)..' — use Metadata > Read Metadata from File.','warning') end
    end
  end)
end)
