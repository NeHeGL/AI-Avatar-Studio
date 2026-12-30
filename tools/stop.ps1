# Stops AI Avatar Studio: its servers and its app window. A browser tab is left alone (its title carries the browser's name after ours).
foreach ($p in 8765, 8770, 8771, 8772, 8773, 8774, 8775) {
    Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
}
Add-Type 'using System;using System.Runtime.InteropServices;public class AvatarWin{[DllImport("user32.dll")]public static extern IntPtr FindWindowEx(IntPtr p,IntPtr a,string c,string t);[DllImport("user32.dll")]public static extern bool PostMessage(IntPtr h,uint m,IntPtr w,IntPtr l);}'
$h = [IntPtr]::Zero
while (($h = [AvatarWin]::FindWindowEx([IntPtr]::Zero, $h, "Chrome_WidgetWin_1", "AI Avatar Studio")) -ne [IntPtr]::Zero) {
    [AvatarWin]::PostMessage($h, 0x10, [IntPtr]::Zero, [IntPtr]::Zero) | Out-Null  # WM_CLOSE
}
