// Test harness for macapp/: compiled by tests/test_macapp.py together with Model.swift,
// Supervisor.swift, Icon.swift and Views.swift (not App.swift or the app's own main.swift), and
// run against a fake `.venv/bin/python` in a temporary folder. It never starts Dictum.
import AppKit
import Foundation
import SwiftUI

let testEnv = ProcessInfo.processInfo.environment
let home = testEnv["DICTUM_TEST_HOME"]!
let repo = testEnv["DICTUM_TEST_REPO"]!
let testDir = testEnv["DICTUM_TEST_DIR"]!

func log(_ msg: String) {}

func dictumEnvironment() -> [String: String] {
    var env = ProcessInfo.processInfo.environment
    env["HF_HUB_OFFLINE"] = "1"
    return env
}

func say(_ line: String) {
    print(line)
    fflush(stdout)
}

func events() -> [String] {
    ((try? String(contentsOfFile: testDir + "/events.log", encoding: .utf8)) ?? "")
        .split(separator: "\n").map(String.init)
}

func count(_ prefix: String) -> Int { events().filter { $0.hasPrefix(prefix) }.count }

func waitFor(_ seconds: Double, _ condition: () -> Bool) async -> Bool {
    let end = Date().addingTimeInterval(seconds)
    while Date() < end {
        if condition() { return true }
        try? await Task.sleep(nanoseconds: 20_000_000)
    }
    return condition()
}

func sleep(_ seconds: Double) async { try? await Task.sleep(nanoseconds: UInt64(seconds * 1e9)) }

func setMode(_ mode: String) {
    try? mode.write(toFile: testDir + "/mode", atomically: true, encoding: .utf8)
}

func decode(_ json: String) -> AppData {
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    return try! decoder.decode(AppData.self, from: Data(json.utf8))
}

// MARK: - scenarios

func supervisorScenario(_ name: String) async {
    let s = Supervisor()
    if name != "env" { s.busyFile = testDir + "/busy" }     // "env" looks at the default
    var exitedAt: Date?
    s.onRunningChange = { running in if !running { exitedAt = Date() } }
    switch name {
    case "env":
        setMode("busy")
        s.start()
        _ = await waitFor(5) { count("start") == 1 }
        say("busyFile=\(s.busyFile) tempDir=\(NSTemporaryDirectory())")
    case "wait":
        // a dictation in progress: the restart holds off until the child's busy file is gone
        setMode("busy")
        s.start()
        _ = await waitFor(5) { count("start") == 1 }
        _ = await waitFor(2) { FileManager.default.fileExists(atPath: s.busyFile) }
        say("busy=\(s.isBusy)")
        s.restart()
        await sleep(1.5)
        say("termWhileBusy=\(count("term"))")
        try? FileManager.default.removeItem(atPath: s.busyFile)
        let restarted = await waitFor(8) { count("start") == 2 }
        say("termAfterRelease=\(count("term")) restarted=\(restarted)")
    case "stale":
        // a busy file that does not hold the running child's PID does not hold the restart up
        setMode("stale")
        s.start()
        _ = await waitFor(5) { count("start") == 1 }
        s.restart()
        let termed = await waitFor(3) { count("term") == 1 }
        say("termed=\(termed)")
        say("restarted=\(await waitFor(8) { count("start") == 2 })")
    case "cap":
        // busy for ever: SIGTERM only after maxBusyWait
        s.maxBusyWait = 1.0
        setMode("busy")
        s.start()
        _ = await waitFor(5) { count("start") == 1 }
        _ = await waitFor(2) { FileManager.default.fileExists(atPath: s.busyFile) }
        let t0 = Date()
        s.restart()
        let termed = await waitFor(5) { count("term") == 1 }
        say("termed=\(termed) after=\(String(format: "%.2f", Date().timeIntervalSince(t0)))")
    case "grace":
        // a child that ignores SIGTERM is killed only after killGrace
        s.maxBusyWait = 0.2
        s.killGrace = 1.5
        setMode("stubborn")
        s.start()
        _ = await waitFor(5) { count("start") == 1 }
        _ = await waitFor(2) { FileManager.default.fileExists(atPath: s.busyFile) }
        s.restart()
        _ = await waitFor(5) { count("term") == 1 }
        let termAt = Date()
        _ = await waitFor(8) { exitedAt != nil }
        say("gap=\(String(format: "%.2f", (exitedAt ?? Date()).timeIntervalSince(termAt)))")
        say("restarted=\(await waitFor(8) { count("start") == 2 })")
    case "signals":
        // a settings restart sends SIGTERM only; quitting the app then sends SIGINT
        s.maxBusyWait = 0.2
        setMode("normal")
        s.start()
        _ = await waitFor(5) { count("start") == 1 }
        s.restart()
        let restarted = await waitFor(8) { count("start") == 2 }
        say("restartTerm=\(count("term")) restartInt=\(count("int")) restarted=\(restarted)")
        s.stopAndWait(3)
        say("quitInt=\(count("int")) quitTerm=\(count("term")) gone=\(!s.isRunning)")
    default:
        say("unknown scenario \(name)")
    }
    s.stop()
    await sleep(0.3)
}

func allPermissions(_ granted: Bool) -> Permissions {
    Permissions(granted: [.microphone: granted, .accessibility: granted, .inputMonitoring: granted,
                          .screenRecording: false], fnUsage: 0)
}

/// The pending speech-model switch lives in a file here, so a second run of the harness (the
/// next launch of the app) sees what the first one left behind.
func fileStore() -> SwitchStore {
    let path = testDir + "/pending.json"
    return SwitchStore(
        get: { (try? Data(contentsOf: URL(fileURLWithPath: path))).flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: String] } },
        set: { value in
            if let value { try? JSONSerialization.data(withJSONObject: value).write(to: URL(fileURLWithPath: path)) }
            else { try? FileManager.default.removeItem(atPath: path) }
        })
}

@MainActor
func modelScenario(_ name: String) async {
    let wantsChild = name.hasPrefix("grants") || name.hasPrefix("defer")
    let sup: Supervisor? = wantsChild ? Supervisor() : nil
    sup?.busyFile = testDir + "/busy"
    let m = DictumModel(supervisor: sup)
    let store = fileStore()
    m.switchStore = store
    var granted = !name.hasPrefix("grants")
    m.permissionsProvider = { allPermissions(granted) }
    m.permissions = allPermissions(granted)
    if wantsChild {
        sup?.start()
        _ = await waitFor(5) { count("start") == 1 }
        m.childRunning(true)
    }
    await m.load()
    switch name {
    case "badge":
        say("badge=\(m.setupIssueCount) problem=\(m.cleanupProblem)")
    case "setup":
        // the Setup page's cleanup rows, as SetupPage decides them
        let cleanup = m.data?.cleanup ?? [:]
        say("badge=\(m.setupIssueCount) problem=\(m.cleanupProblem) rulesRow=\(cleanup["rules"] != nil) localRow=\(SetupPage.showsLocalRow(cleanup))")
    case "rows":
        // what each cleanup row on the Setup page shows
        let cleanup = m.data?.cleanup ?? [:]
        for name in ["rules", "local", "claude", "api"] {
            say("row-\(name)=\(cleanup[name] == nil ? "absent" : "\(SetupPage.cleanupRowState(cleanup[name], problem: m.cleanupProblem))")")
        }
    case "cleanup-note":
        say("note=\(SettingsPage.cleanupNote(m.data) ?? "none")")
        say("localModel=\(m.data?.localModel ?? "nil")")
    case "keeps":
        say("history=\(m.isOn("history")) crash=\(m.isOn("crash_recovery")) keeps=\(m.keepsLastRecording) switchEnabled=\(m.keepsRecordingSwitchEnabled)")
    case "tiles":
        let tiles = HomePage.extraTiles(m.data!.stats!).map { "\($0.0)|\($0.1)" }
        say("tiles=" + tiles.joined(separator: ";"))
        say("columns=\(HomePage.statsColumns(4 + tiles.count))")
        say("caption=\(HomePage.editCaption(m.data!.stats!) ?? "none")")
    case "grants":
        granted = true
        m.refreshPermissions()
        say("toast=\(m.toast ?? "none")")
        say("restarted=\(await waitFor(8) { count("start") == 2 })")
        m.refreshPermissions()
        await sleep(1.0)
        say("starts=\(count("start"))")
    case "grants-already":
        m.refreshPermissions()
        await sleep(1.0)
        say("starts=\(count("start"))")
    case "speech", "speech-interrupt":
        m.set("speech", "parakeet")
        if name == "speech-interrupt" {
            _ = await waitFor(5) { count("call warmup") == 1 }
            say("pending=\(store.get() == nil ? "none" : "kept")")
            exit(0)                           // the app quits mid-download
        }
        await m.waitForWrites()
        say("speech=\(m.text("speech")) pending=\(store.get() == nil ? "none" : "kept")")
    case "relaunch":
        let message = await m.settleInterruptedSpeechSwitch()
        say("message=\(message ?? "none")")
        say("pending=\(store.get() == nil ? "none" : "kept") speech=\(m.text("speech"))")
    case "defer":
        m.set("sounds", "false")            // schedules a restart 1.2 s after it is saved
        m.set("speech", "parakeet")         // whose download takes a few seconds
        await sleep(2.6)
        say("startsDuringDownload=\(count("start"))")
        await m.waitForWrites()
        say("restarted=\(await waitFor(8) { count("start") == 2 })")
        say("speech=\(m.text("speech"))")
    default:
        say("unknown scenario \(name)")
    }
    sup?.stop()
    await sleep(0.3)
}

let scenario = CommandLine.arguments.dropFirst().first ?? ""
Task { @MainActor in
    if scenario.hasPrefix("supervisor-") {
        await supervisorScenario(String(scenario.dropFirst("supervisor-".count)))
    } else if scenario.hasPrefix("model-") {
        await modelScenario(String(scenario.dropFirst("model-".count)))
    } else {
        say("unknown scenario \(scenario)")
    }
    exit(0)
}
dispatchMain()
