tell application "System Events"
  tell process "Adobe Lightroom Classic"
    repeat 60 times
      repeat with w in windows
        try
          if (value of every static text of w) contains "Save metadata to file?" then
            if exists button "Continue" of w then
              click button "Continue" of w
              return "confirmed save"
            end if
          end if
        end try
      end repeat
      delay 0.15
    end repeat
  end tell
end tell
return "no matching save confirmation"
