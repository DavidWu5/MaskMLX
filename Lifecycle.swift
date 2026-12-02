import AppKit
import Foundation

// No Accessibility permission required. Watches only while the model is running.
guard (3...4).contains(CommandLine.arguments.count),
      let worker = Int32(CommandLine.arguments[2]), worker > 1 else { exit(2) }
let root = URL(fileURLWithPath: CommandLine.arguments[1])
let request = root.appendingPathComponent("run/stop-request.txt")
let bundleID = "com.adobe.LightroomClassicCC7"
let workspace = NSWorkspace.shared
var watched: [pid_t: DispatchSourceProcess] = [:]
var requested = false
func log(_ s: String) { print(s); fflush(stdout) }
func requestShutdown() {
    guard !requested else { return }
    do {
        try String(worker).write(to: request, atomically: true, encoding: .utf8)
        requested = true
        log("Lightroom exited; graceful shutdown requested for worker \(worker)")
    } catch { log("Shutdown request failed: \(error)") }
}
func watchLightroomProcess(_ pid: pid_t) {
    guard pid > 1, watched[pid] == nil else { return }
    let source = DispatchSource.makeProcessSource(identifier: pid, eventMask: .exit, queue: .main)
    source.setEventHandler { requestShutdown() }
    watched[pid] = source
    source.resume()
    log("Watching Lightroom process \(pid) exit")
    // If the process exited between detection and subscription, request shutdown.
    if kill(pid, 0) != 0 && errno == ESRCH { requestShutdown() }
}
let observer = workspace.notificationCenter.addObserver(
    forName: NSWorkspace.didTerminateApplicationNotification, object: nil, queue: .main
) { note in
    guard let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication,
          app.bundleIdentifier == bundleID else { return }
    requestShutdown()
}
let launchObserver = workspace.notificationCenter.addObserver(
    forName: NSWorkspace.didLaunchApplicationNotification, object: nil, queue: .main
) { note in
    guard let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication,
          app.bundleIdentifier == bundleID else { return }
    watchLightroomProcess(app.processIdentifier)
}
let workerSource = DispatchSource.makeProcessSource(identifier: worker, eventMask: .exit, queue: .main)
workerSource.setEventHandler {
    workspace.notificationCenter.removeObserver(observer)
    workspace.notificationCenter.removeObserver(launchObserver)
    log("Worker exited; lifecycle observer exiting")
    exit(0)
}
workerSource.resume()
if CommandLine.arguments.count == 4, let pid=Int32(CommandLine.arguments[3]) {
    watchLightroomProcess(pid)
}
for app in workspace.runningApplications where app.bundleIdentifier == bundleID && !app.isTerminated {
    watchLightroomProcess(app.processIdentifier)
}
if watched.isEmpty && ProcessInfo.processInfo.environment["MASKMLX_EXPECT_LIGHTROOM"] == "1" {
    requestShutdown()
}
if kill(worker,0) != 0 && errno == ESRCH { exit(0) }
log("Lifecycle observer ready for worker \(worker)")
// libdispatch main queue receives kernel process-exit events.
dispatchMain()
