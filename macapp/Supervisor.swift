import Foundation

/// Runs dictum as a child process and keeps it up: restarts it after a crash (e.g. a Metal
/// GPU-timeout abort under swap), restarts it on request when the window changed a setting,
/// and stops trying, saying why, if it can't stay up.
final class Supervisor {
    private let lock = NSLock()
    private var child: Process?
    private var restartWanted = false     // only ever for the child that is running now
    private var restartWaiting = false    // a restart is waiting for a dictation to finish
    private var stopping = false          // the app is quitting: start nothing more
    private var looping = false
    /// Where dictum keeps its PID while a dictation is in progress (it is told in DICTUM_BUSY_FILE).
    /// A settings restart waits while that file exists and holds the running child's PID.
    var busyFile = NSTemporaryDirectory() + "dictum-busy-\(getpid())"
    /// How long a settings restart waits for a dictation (hands-free ones can run 10 minutes).
    var maxBusyWait: TimeInterval = 15 * 60
    /// After SIGTERM dictum may finish a dictation already released (up to 10 s) before it
    /// exits; only after this long is it killed.
    var killGrace: TimeInterval = 15
    var onRunningChange: ((Bool) -> Void)?
    /// It stopped trying (crashes, or the venv can't run). The app stays open to say so.
    var onGiveUp: ((String) -> Void)?

    var isRunning: Bool { lock.withLock { child?.isRunning ?? false } }

    func start() {
        let begin = lock.withLock { () -> Bool in
            guard !looping && !stopping else { return false }
            looping = true
            return true
        }
        if begin { Thread.detachNewThread { [self] in loop() } }
    }

    /// Stop dictum and start it again at once: it reads the new settings when it starts. With
    /// no dictum running (between crash retries), the next start reads them anyway.
    /// A dictation in progress is never cut off: the restart waits for it (at most `maxBusyWait`).
    func restart() {
        let target = lock.withLock { () -> Process? in
            guard let p = child, p.isRunning, !restartWanted, !restartWaiting, !stopping else { return nil }
            restartWaiting = true
            return p
        }
        guard let p = target else { return }
        Thread.detachNewThread { [self] in
            let deadline = Date().addingTimeInterval(maxBusyWait)
            while p.isRunning && Date() < deadline && !lock.withLock({ stopping }) && isBusy(p) {
                Thread.sleep(forTimeInterval: 0.2)
            }
            let go = lock.withLock { () -> Bool in
                restartWaiting = false
                // only for the child that was running when asked; a newer one has the new settings
                guard !stopping, child === p, p.isRunning else { return false }
                restartWanted = true
                kill(p.processIdentifier, SIGTERM)
                return true
            }
            guard go else { return }
            let killAt = Date().addingTimeInterval(killGrace)
            while p.isRunning && Date() < killAt { Thread.sleep(forTimeInterval: 0.1) }
            if p.isRunning {
                log("dictum did not exit \(Int(killGrace)) s after SIGTERM: killing it")
                kill(p.processIdentifier, SIGKILL)
            }
        }
    }

    /// Whether the running dictum is in the middle of a dictation: its busy file holds its PID.
    var isBusy: Bool { lock.withLock { child }.map(isBusy) ?? false }

    private func isBusy(_ p: Process) -> Bool {
        guard p.isRunning, let text = try? String(contentsOfFile: busyFile, encoding: .utf8) else { return false }
        return Int32(text.trimmingCharacters(in: .whitespacesAndNewlines)) == p.processIdentifier
    }

    /// Stop dictum for good: the app is quitting (Cmd-Q, the Dock, logout). SIGINT, not the
    /// SIGTERM a settings restart sends: dictum treats it as Quit Dictum in its menu, which gives
    /// the cleanup model it loaded back to Ollama; a restart keeps it loaded for the next process.
    func stop() {
        lock.withLock {
            stopping = true
            if let p = child, p.isRunning { kill(p.processIdentifier, SIGINT) }
        }
    }

    /// stop(), then wait up to `seconds` for dictum to be gone.
    func stopAndWait(_ seconds: TimeInterval) {
        stop()
        let deadline = Date().addingTimeInterval(seconds)
        while isRunning && Date() < deadline { Thread.sleep(forTimeInterval: 0.05) }
    }

    private func giveUp(_ why: String) {
        log(why)
        lock.withLock { looping = false }
        onGiveUp?(why)
    }

    private func loop() {
        var quickCrashes = 0
        while true {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: "\(repo)/.venv/bin/python")
            p.arguments = ["-m", "dictum", "run"]
            p.currentDirectoryURL = URL(fileURLWithPath: repo)
            var environment = dictumEnvironment()
            environment["DICTUM_BUSY_FILE"] = busyFile
            p.environment = environment
            try? FileManager.default.removeItem(atPath: busyFile)    // a leftover of a child that was killed
            p.standardOutput = FileHandle.nullDevice
            let errPath = "\(home)/Library/Logs/dictum-stderr.log"
            // keep the file small: only the last runs matter, so start it afresh once it passes 1 MB
            let errSize = (try? FileManager.default.attributesOfItem(atPath: errPath)[.size] as? Int) ?? 0
            if errSize > 1_000_000 { try? FileManager.default.removeItem(atPath: errPath) }
            if !FileManager.default.fileExists(atPath: errPath) {
                FileManager.default.createFile(atPath: errPath, contents: nil, attributes: [.posixPermissions: 0o600])
            }
            if let errFile = FileHandle(forWritingAtPath: errPath) {
                errFile.seekToEndOfFile()
                p.standardError = errFile
            } else {
                p.standardError = FileHandle.nullDevice
            }
            let started = Date()
            let go = lock.withLock { () -> Bool in
                guard !stopping else { return false }
                do {
                    try p.run()
                } catch {
                    return false
                }
                child = p
                restartWanted = false     // this one starts with the newest settings
                return true
            }
            if !go {
                if lock.withLock({ stopping }) { return }
                giveUp("Dictum couldn't start: \(repo)/.venv/bin/python didn't run. Run `uv sync` in \(repo), then try again.")
                return
            }
            onRunningChange?(true)
            log("started dictum pid \(p.processIdentifier)")
            p.waitUntilExit()
            onRunningChange?(false)
            let ran = Date().timeIntervalSince(started)
            let how = p.terminationReason == .uncaughtSignal ? "signal" : "status"
            log("dictum exited (\(how) \(p.terminationStatus)) after \(Int(ran))s")
            let (wanted, quitting) = lock.withLock { () -> (Bool, Bool) in
                defer { restartWanted = false }
                return (restartWanted, stopping)
            }
            if quitting { return }
            if wanted {
                log("restarting dictum with the new settings")
                continue
            }
            if p.terminationReason == .exit && p.terminationStatus == 0 { exit(0) }  // menu → Quit
            quickCrashes = ran < 60 ? quickCrashes + 1 : 0
            if quickCrashes >= 3 {
                giveUp("Dictum crashed 3 times within a minute of starting, so it stopped trying. "
                       + "The logs say why: ~/Library/Logs/dictum.log and ~/Library/Logs/dictum-stderr.log")
                return
            }
            Thread.sleep(forTimeInterval: 5)
        }
    }
}
