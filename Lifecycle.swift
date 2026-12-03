import AppKit
import Foundation

// No Accessibility permission required. Watches only while the model is running.
// Every mutable observer field is confined to the main actor.
@MainActor
private final class LifecycleObserver {
    private let worker: pid_t
    private let request: URL
    private let bundleID = "com.adobe.LightroomClassicCC7"
    private let workspace = NSWorkspace.shared
    private var watched: [pid_t: DispatchSourceProcess] = [:]
    private var requested = false
    private var observers: [NSObjectProtocol] = []
    private var workerSource: DispatchSourceProcess?

    init(root: URL, worker: pid_t) {
        self.worker = worker
        self.request = root.appendingPathComponent("run/stop-request.txt")
    }

    private func log(_ message: String) {
        FileHandle.standardOutput.write(Data((message + "\n").utf8))
    }

    private func requestShutdown() {
        guard !requested else { return }
        do {
            try String(worker).write(to: request, atomically: true, encoding: .utf8)
            requested = true
            log("Lightroom exited; graceful shutdown requested for worker \(worker)")
        } catch { log("Shutdown request failed: \(error)") }
    }

    private func watchLightroomProcess(_ pid: pid_t) {
        guard pid > 1, watched[pid] == nil else { return }
        let source = DispatchSource.makeProcessSource(identifier: pid, eventMask: .exit, queue: .main)
        source.setEventHandler { [weak self] in
            MainActor.assumeIsolated { self?.requestShutdown() }
        }
        watched[pid] = source
        source.resume()
        log("Watching Lightroom process \(pid) exit")
        if kill(pid, 0) != 0 && errno == ESRCH { requestShutdown() }
    }

    func start(initialPID: pid_t?) {
        let center = workspace.notificationCenter
        let terminated = center.addObserver(
            forName: NSWorkspace.didTerminateApplicationNotification, object: nil, queue: .main
        ) { [weak self] note in
            guard let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication,
                  app.bundleIdentifier == "com.adobe.LightroomClassicCC7" else { return }
            MainActor.assumeIsolated { self?.requestShutdown() }
        }
        let launched = center.addObserver(
            forName: NSWorkspace.didLaunchApplicationNotification, object: nil, queue: .main
        ) { [weak self] note in
            guard let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication,
                  app.bundleIdentifier == "com.adobe.LightroomClassicCC7" else { return }
            let pid = app.processIdentifier
            MainActor.assumeIsolated { self?.watchLightroomProcess(pid) }
        }
        observers = [terminated, launched]
        let source = DispatchSource.makeProcessSource(identifier: worker, eventMask: .exit, queue: .main)
        source.setEventHandler { [weak self] in
            MainActor.assumeIsolated {
                guard let self else { exit(0) }
                for observer in self.observers { self.workspace.notificationCenter.removeObserver(observer) }
                self.log("Worker exited; lifecycle observer exiting")
                exit(0)
            }
        }
        workerSource = source
        source.resume()
        if let initialPID { watchLightroomProcess(initialPID) }
        for app in workspace.runningApplications where app.bundleIdentifier == bundleID && !app.isTerminated {
            watchLightroomProcess(app.processIdentifier)
        }
        if watched.isEmpty && ProcessInfo.processInfo.environment["MASKMLX_EXPECT_LIGHTROOM"] == "1" {
            requestShutdown()
        }
        if kill(worker, 0) != 0 && errno == ESRCH { exit(0) }
        log("Lifecycle observer ready for worker \(worker)")
    }
}

guard (3...4).contains(CommandLine.arguments.count),
      let worker = Int32(CommandLine.arguments[2]), worker > 1 else { exit(2) }
let root = URL(fileURLWithPath: CommandLine.arguments[1])
let initialPID = CommandLine.arguments.count == 4 ? Int32(CommandLine.arguments[3]) : nil
private let observer = MainActor.assumeIsolated {
    let observer = LifecycleObserver(root: root, worker: worker)
    observer.start(initialPID: initialPID)
    return observer
}
// Keep the observer alive while the main dispatch queue receives exit events.
withExtendedLifetime(observer) { dispatchMain() }
