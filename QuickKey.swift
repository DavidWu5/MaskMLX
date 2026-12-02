import AppKit
import ApplicationServices
import Foundation

let root = URL(fileURLWithPath: CommandLine.arguments[1])
let appID = "com.adobe.LightroomClassicCC7"
let quickTitle = "MaskMLX Quick Prompt"
var tap: CFMachPort?
var last = Date.distantPast
func log(_ text: String) { print(text); fflush(stdout) }
func attr(_ el: AXUIElement, _ name: String) -> CFTypeRef? {
    var v: CFTypeRef?; guard AXUIElementCopyAttributeValue(el, name as CFString, &v) == .success else { return nil }; return v
}
func element(_ el: AXUIElement, _ name: String) -> AXUIElement? {
    guard let v = attr(el,name), CFGetTypeID(v) == AXUIElementGetTypeID() else {return nil}
    return (v as! AXUIElement)
}
func str(_ el: AXUIElement, _ name: String) -> String { attr(el,name) as? String ?? "" }
func children(_ el: AXUIElement) -> [AXUIElement] { attr(el,kAXChildrenAttribute) as? [AXUIElement] ?? [] }
func search(_ el: AXUIElement, _ title: String, _ depth: Int) -> AXUIElement? {
    if str(el,kAXTitleAttribute).trimmingCharacters(in:.whitespacesAndNewlines) == title {return el}
    if depth > 0 {for c in children(el) { if let hit = search(c,title,depth-1) {return hit} }}
    return nil
}
func invokeMenu(_ app: AXUIElement) -> Bool {
    guard let bar=element(app,kAXMenuBarAttribute), let file=search(bar,"File",1),
          let extra=search(file,"Plug-in Extras",3), let item=search(extra,"MaskMLX — Quick Segmentation",4) else {log("menu not found"); return false}
    let marker=root.appendingPathComponent("run/quick-request.txt")
    do {try String(Date().timeIntervalSince1970).write(to:marker,atomically:true,encoding:.utf8)}
    catch {log("marker error: \(error)");return false}
    let r=AXUIElementPerformAction(item,kAXPressAction as CFString)
    log("menu press \(r.rawValue)")
    if r != .success {try? FileManager.default.removeItem(at:marker)}
    return r == .success
}
func callback(_ proxy: CGEventTapProxy, _ type: CGEventType, _ ev: CGEvent, _ data: UnsafeMutableRawPointer?) -> Unmanaged<CGEvent>? {
    if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {if let tap=tap {CGEvent.tapEnable(tap:tap,enable:true)}; return Unmanaged.passUnretained(ev)}
    guard type == .keyDown, let front=NSWorkspace.shared.frontmostApplication, front.bundleIdentifier == appID else {return Unmanaged.passUnretained(ev)}
    let code=ev.getIntegerValueField(.keyboardEventKeycode)
    let flags=ev.flags.intersection([.maskShift,.maskControl,.maskAlternate,.maskCommand])
    guard (code == 35 && flags == .maskShift) || ((code == 36 || code == 76) && flags.isEmpty) else {return Unmanaged.passUnretained(ev)}
    let app=AXUIElementCreateApplication(front.processIdentifier)
    let window=element(app,kAXFocusedWindowAttribute)
    let title=window.map{str($0,kAXTitleAttribute)} ?? ""
    if code == 36 || code == 76 {
        if title == quickTitle, let window=window, let button=search(window,"Generate mask",3) {
            if attr(button,kAXEnabledAttribute) as? Bool == true { DispatchQueue.main.async { _ = AXUIElementPerformAction(button,kAXPressAction as CFString) } }
            return nil
        }
        return Unmanaged.passUnretained(ev)
    }
    if title == quickTitle {return nil}
    guard title.contains("Lightroom Classic") else {return Unmanaged.passUnretained(ev)}
    if let focused=element(app,kAXFocusedUIElementAttribute), [kAXTextFieldRole,kAXTextAreaRole,kAXComboBoxRole].contains(str(focused,kAXRoleAttribute)) {return Unmanaged.passUnretained(ev)}
    if ev.getIntegerValueField(.keyboardEventAutorepeat) != 0 || Date().timeIntervalSince(last)<0.5 {return nil}
    last=Date()
    DispatchQueue.main.async { _ = invokeMenu(app) }
    return nil
}
log("Accessibility trusted: \(AXIsProcessTrusted())")
let mask: CGEventMask = 1 << CGEventType.keyDown.rawValue
guard let t=CGEvent.tapCreate(tap:.cgSessionEventTap,place:.headInsertEventTap,options:.defaultTap,eventsOfInterest:mask,callback:callback,userInfo:nil) else { log("Unable to create shortcut event tap (Accessibility/Input Monitoring permission required)"); exit(1) }
tap=t
let source=CFMachPortCreateRunLoopSource(kCFAllocatorDefault,t,0)
CFRunLoopAddSource(CFRunLoopGetCurrent(),source,.commonModes)
CGEvent.tapEnable(tap:t,enable:true)
log("Shift+P shortcut ready (Lightroom only)")
CFRunLoopRun()
