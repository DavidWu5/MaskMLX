tell application "System Events"
  tell process "Adobe Lightroom Classic"
    repeat 50 times
      if exists window "Read Metadata from File" then
        set w to window "Read Metadata from File"
        if (value of every static text of w) contains "Read metadata from the selected file?" then
          if exists button "Read" of w then
            click button "Read" of w
            return "confirmed"
          end if
        end if
      end if
      delay 0.15
    end repeat
  end tell
end tell
return "no matching confirmation"
