import AppKit
import ApplicationServices
import AVFoundation
import IOKit.hid
import SwiftUI

// MARK: - What `dictum app-data` prints

enum SettingValue: Decodable, Equatable {
    case flag(Bool)
    case text(String)

    init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if let b = try? c.decode(Bool.self) { self = .flag(b) } else { self = .text(try c.decode(String.self)) }
    }

    var isOn: Bool { if case .flag(let b) = self { return b } else { return false } }
    var text: String {
        switch self {
        case .text(let s): return s
        case .flag(let b): return b ? "true" : "false"
        }
    }
}

struct AppData: Decodable {
    struct Speech: Decodable {
        struct Option: Decodable {
            let downloaded: Bool?
            let sizeGb: Double?
        }
        let backend: String
        let name: String
        let model: String
        let sizeGb: Double?
        let downloaded: Bool?
        let options: [String: Option]?
    }
    struct CleanupPath: Decodable {
        let ready: Bool
        let detail: String
    }
    struct Term: Decodable, Identifiable, Hashable {
        let term: String
        let heard: [String]
        var id: String { term }
    }
    struct Dictation: Decodable, Identifiable, Hashable {
        let at: Double
        let app: String
        let text: String
        var id: String { "\(at)-\(app)" }
        var date: Date { Date(timeIntervalSince1970: at) }
    }
    struct Stats: Decodable {
        struct Wait: Decodable { let p50: Double? }
        struct Streak: Decodable { let current: Int; let longest: Int }
        struct EditRate: Decodable { let checked: Int; let edited: Int; let rate: Double }
        let dictations: Int
        let words: Int?
        let wordsPerMinute: Double?
        let timeSavedSeconds: Double?
        let wait: Wait?
        let streak: Streak?
        let editRate: EditRate?
    }

    let version: String
    var settings: [String: SettingValue]
    let choices: [String: [String]]
    let speech: Speech
    let cleanup: [String: CleanupPath]
    /// The Ollama model that cleans on this Mac; "" when there is none (rules only). Absent in
    /// an older dictum, which the window reads as "unknown", so it says nothing about it.
    let localModel: String?
    let dictionary: [Term]
    let recent: [Dictation]
    let stats: Stats?
}

// MARK: - macOS permissions, checked here: Dictum.app holds them for the dictum it runs

enum Privacy: String, CaseIterable, Identifiable {
    case microphone, accessibility, inputMonitoring, screenRecording
    var id: String { rawValue }

    var title: String {
        switch self {
        case .microphone: return "Microphone"
        case .accessibility: return "Accessibility"
        case .inputMonitoring: return "Input Monitoring"
        case .screenRecording: return "Screen Recording"
        }
    }
    var why: String {
        switch self {
        case .microphone: return "Hears you while you hold the key."
        case .accessibility: return "Puts the text into the app you're using."
        case .inputMonitoring: return "Notices when you hold the key."
        case .screenRecording: return "Optional. Reads names on screen to spell them right."
        }
    }
    var symbol: String {
        switch self {
        case .microphone: return "mic"
        case .accessibility: return "accessibility"
        case .inputMonitoring: return "keyboard"
        case .screenRecording: return "rectangle.dashed.badge.record"
        }
    }
    var required: Bool { self != .screenRecording }

    private var pane: String {
        let name = ["microphone": "Microphone", "accessibility": "Accessibility",
                    "inputMonitoring": "ListenEvent", "screenRecording": "ScreenCapture"][rawValue]!
        return "x-apple.systempreferences:com.apple.preference.security?Privacy_\(name)"
    }

    /// Ask macOS (which adds Dictum to the list the first time) and open the pane where it's switched on.
    func ask() {
        switch self {
        case .microphone:
            if AVCaptureDevice.authorizationStatus(for: .audio) == .notDetermined {
                AVCaptureDevice.requestAccess(for: .audio) { _ in }
                return
            }
        case .accessibility:
            let prompt = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
            _ = AXIsProcessTrustedWithOptions([prompt: true] as CFDictionary)
        case .inputMonitoring:
            _ = IOHIDRequestAccess(kIOHIDRequestTypeListenEvent)
        case .screenRecording:
            _ = CGRequestScreenCaptureAccess()
        }
        if let url = URL(string: pane) { NSWorkspace.shared.open(url) }
    }
}

struct Permissions: Equatable {
    var granted: [Privacy: Bool]
    /// System Settings → Keyboard → "Press 🌐 key to": 0 is "Do Nothing" (nil: never changed).
    var fnUsage: Int?

    var requiredGranted: Bool { Privacy.allCases.filter(\.required).allSatisfy { granted[$0] == true } }
    var fnKeyFree: Bool { fnUsage == 0 }
    /// Set to something else on purpose (emoji, input source, Apple's dictation). Never changed
    /// (nil) often works anyway, because Dictum takes the key first, so it is only a tip then.
    var fnKeyTaken: Bool { (fnUsage ?? 0) != 0 }

    static func current() -> Permissions {
        Permissions(granted: [
            .microphone: AVCaptureDevice.authorizationStatus(for: .audio) == .authorized,
            .accessibility: AXIsProcessTrusted(),
            .inputMonitoring: IOHIDCheckAccess(kIOHIDRequestTypeListenEvent) == kIOHIDAccessTypeGranted,
            .screenRecording: CGPreflightScreenCaptureAccess(),
        ], fnUsage: UserDefaults(suiteName: "com.apple.HIToolbox")?.object(forKey: "AppleFnUsageType") as? Int)
    }
}

// MARK: - Calling dictum's own commands, so the rules for its files stay in Python

enum DictumCLI {
    struct Result {
        let status: Int32
        let out: Data
        let err: String
    }

    static func run(_ arguments: [String], online: Bool = false) async -> Result {
        await withCheckedContinuation { done in
            DispatchQueue.global(qos: .userInitiated).async {
                let p = Process()
                p.executableURL = URL(fileURLWithPath: "\(repo)/.venv/bin/python")
                p.arguments = ["-m", "dictum"] + arguments
                p.currentDirectoryURL = URL(fileURLWithPath: repo)
                var env = dictumEnvironment()
                if online { env.removeValue(forKey: "HF_HUB_OFFLINE") }   // a model download
                p.environment = env
                let out = Pipe(), err = Pipe()
                p.standardOutput = out
                p.standardError = err
                do {
                    try p.run()
                } catch {
                    done.resume(returning: Result(status: -1, out: Data(), err: "\(error)"))
                    return
                }
                // Read both pipes at once: a full stderr pipe would otherwise stall the child.
                var errData = Data()
                let errRead = DispatchGroup()
                errRead.enter()
                DispatchQueue.global().async {
                    errData = err.fileHandleForReading.readDataToEndOfFile()
                    errRead.leave()
                }
                let outData = out.fileHandleForReading.readDataToEndOfFile()
                errRead.wait()
                p.waitUntilExit()
                done.resume(returning: Result(status: p.terminationStatus, out: outData,
                                              err: String(decoding: errData, as: UTF8.self)))
            }
        }
    }
}

// MARK: - A speech-model switch whose download has not finished

/// Picking a speech model that is not on this Mac saves the choice first (the download reads it
/// from the config file), so the choice is also kept here until the download is over. If the
/// app quits, or the Mac sleeps or crashes, in between, the next launch puts the old model back
/// instead of starting Dictum on a model that is not there.
struct SwitchStore {
    var get: () -> [String: String]?
    var set: ([String: String]?) -> Void

    static let standard = SwitchStore(
        get: { UserDefaults.standard.dictionary(forKey: "pendingSpeechSwitch") as? [String: String] },
        set: { UserDefaults.standard.set($0, forKey: "pendingSpeechSwitch") })
}

// MARK: - The window's state

@MainActor
final class DictumModel: ObservableObject {
    @Published var data: AppData?
    @Published var permissions = Permissions.current()
    @Published var running = false
    @Published var downloading = false
    @Published var toast: String?
    @Published var loadError: String?
    @Published var failure: String?      // dictum stopped and the app gave up restarting it

    let supervisor: Supervisor?
    var isPreview: Bool { supervisor == nil }
    var permissionsProvider: () -> Permissions = Permissions.current
    var switchStore = SwitchStore.standard
    private var restartScheduled = false
    private var restartHeldForDownload = false
    private var timer: Timer?
    private var pendingRestart: DispatchWorkItem?
    private var restarting = false
    private var toastID = 0
    // Every write (a setting, a dictionary word, a download) runs after the one before it:
    // each rewrites a whole file, so two at once could lose one.
    private var writes: Task<Void, Never>?
    private var pendingWrites = 0

    init(supervisor: Supervisor?) { self.supervisor = supervisor }

    var setupIssueCount: Int {
        var n = Privacy.allCases.filter { $0.required && permissions.granted[$0] != true }.count
        if hotkey == "fn" && permissions.fnKeyTaken { n += 1 }
        if data?.speech.downloaded == false { n += 1 }
        if cleanupProblem { n += 1 }
        return n
    }

    /// Cleanup is a problem only when nothing can do it: a ready "rules" entry (rules only is
    /// the intended setup) or any other ready path means it is fine.
    var cleanupProblem: Bool {
        guard let paths = data?.cleanup, !paths.isEmpty else { return false }
        return !paths.values.contains { $0.ready }
    }

    /// The last recording is kept only while History is on, whatever the stored setting says.
    var keepsLastRecording: Bool { isOn("history") && isOn("crash_recovery") }
    /// The switch for it can be used only while History is on.
    var keepsRecordingSwitchEnabled: Bool { isOn("history") }

    var hotkey: String { data?.settings["hotkey"]?.text ?? "fn" }
    var hotkeyLabel: String { hotkey == "right_cmd" ? "right ⌘" : "fn" }

    func isOn(_ key: String) -> Bool { data?.settings[key]?.isOn ?? false }
    func text(_ key: String) -> String { data?.settings[key]?.text ?? "" }

    // ---- refreshing

    func windowOpened() {
        refresh()
        timer?.invalidate()
        timer = Timer.scheduledTimer(withTimeInterval: 15, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.refresh() }
        }
    }

    func windowClosed() {
        timer?.invalidate()
        timer = nil
    }

    func refresh() {
        refreshPermissions()
        Task { await load() }
    }

    func refreshPermissions() {
        let now = permissionsProvider()
        guard now != permissions else { return }
        let wasReady = permissions.requiredGranted
        permissions = now
        // A dictum that started before the grants can't hear the key or the microphone, and a
        // key listener that failed at launch stays dead: start it again once all are allowed.
        if !wasReady && now.requiredGranted && running && supervisor != nil && failure == nil {
            restartNow("Permissions allowed. Restarting Dictum so it can hear you…")
        }
    }

    func waitForWrites() async { await writes?.value }

    func load() async {
        let result = await DictumCLI.run(["app-data"])
        guard result.status == 0 else {
            loadError = "Couldn't read Dictum's settings (\(result.err.split(separator: "\n").last ?? "exit \(result.status)"))"
            return
        }
        do {
            let decoder = JSONDecoder()
            decoder.keyDecodingStrategy = .convertFromSnakeCase
            var fresh = try decoder.decode(AppData.self, from: result.out)
            if pendingWrites > 0, let shown = data?.settings {
                fresh.settings = shown      // a change still being saved: keep showing it
            }
            data = fresh
            loadError = nil
        } catch {
            loadError = "Couldn't read Dictum's settings (\(error.localizedDescription))"
        }
    }

    func childRunning(_ isRunning: Bool) {
        running = isRunning
        if isRunning && restarting {
            restarting = false
            show("Dictum restarted with your changes")
        }
    }

    // ---- changing things

    /// Run `work` after every write queued before it.
    private func write(_ work: @escaping @MainActor () async -> Void) {
        let before = writes
        pendingWrites += 1
        writes = Task { @MainActor in
            await before?.value
            await work()
            self.pendingWrites -= 1
        }
    }

    func set(_ key: String, _ value: String) {
        guard data?.settings[key]?.text != value else { return }
        let previous = data?.settings[key]?.text
        data?.settings[key] = value == "true" ? .flag(true) : value == "false" ? .flag(false) : .text(value)
        let needsDownload = key == "speech" && data?.speech.options?[value]?.downloaded == false
        write { [weak self] in
            guard let self else { return }
            if needsDownload, let previous {
                self.switchStore.set(["key": key, "value": value, "previous": previous])
                // a restart already scheduled must not start dictum on a model that is not there yet
                self.restartHeldForDownload = self.restartScheduled
                self.pendingRestart?.cancel()
                self.restartScheduled = false
            }
            let result = await DictumCLI.run(["app-set", key, value])
            if result.status != 0 {
                self.switchStore.set(nil)
                self.show(result.err.trimmingCharacters(in: .whitespacesAndNewlines)
                    .replacingOccurrences(of: "not changed: ", with: "Not changed: "))
                self.pendingWrites -= 1      // let the reload show what is really saved
                await self.load()
                self.pendingWrites += 1
                if self.restartHeldForDownload { self.restartHeldForDownload = false; self.restartNow() }
                return
            }
            if needsDownload {
                // switch only once the new model is on this Mac; if it never arrives, put the old
                // choice back, or the next start would try to load a model that is not there
                if await !self.download(), let previous {
                    _ = await DictumCLI.run(["app-set", key, previous])
                    self.pendingWrites -= 1      // the picker shows what is saved again
                    await self.load()
                    self.pendingWrites += 1
                }
                self.switchStore.set(nil)
                if self.restartHeldForDownload { self.restartHeldForDownload = false; self.restartNow() }
            } else {
                self.restartSoon()
            }
        }
    }

    /// At launch, before dictum starts: a speech-model switch that never finished downloading is
    /// undone, unless the model got there after all. Returns what to tell the user, if anything.
    func settleInterruptedSpeechSwitch() async -> String? {
        guard let pending = switchStore.get(), let key = pending["key"], let value = pending["value"],
              let previous = pending["previous"] else { return nil }
        await load()
        guard let speech = data?.speech else { return nil }      // can't tell: keep the record, try next launch
        switchStore.set(nil)
        guard speech.backend == value, speech.downloaded == false else { return nil }
        _ = await DictumCLI.run(["app-set", key, previous])
        await load()
        return "The speech model download didn't finish, so Dictum went back to \(Format.speech(previous))."
    }

    /// Several switches flipped in a row restart Dictum once, a moment after the last one.
    private func restartSoon() {
        pendingRestart?.cancel()
        restartScheduled = true
        let work = DispatchWorkItem { [weak self] in self?.restartNow() }
        pendingRestart = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.2, execute: work)
        show("Saved. Dictum restarts in a moment to use it.")
    }

    func restartNow(_ why: String? = nil) {
        pendingRestart?.cancel()
        restartScheduled = false
        if failure != nil {          // it had given up: start it again instead
            tryAgain()
            return
        }
        guard let supervisor else {
            show("Restarted (preview: no Dictum is running)")
            return
        }
        restarting = true
        show(supervisor.isBusy ? "Finishing your dictation, then restarting Dictum…" : (why ?? "Restarting Dictum…"))
        supervisor.restart()
    }

    // "--": a word that starts with "-" is a word, not an option
    func teach(_ term: String, heard: [String]) {
        write { [weak self] in
            guard let self else { return }
            let result = await DictumCLI.run(["teach", "--", term] + heard)
            let said = String(decoding: result.out, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
            self.show(result.status == 0 ? (said.isEmpty ? "Added “\(term)”" : said)
                      : result.err.trimmingCharacters(in: .whitespacesAndNewlines))
            await self.load()
        }
    }

    func remove(_ term: String) {
        write { [weak self] in
            guard let self else { return }
            let result = await DictumCLI.run(["teach", "--remove", "--", term])
            self.show(result.status == 0 ? "Removed “\(term)”" : result.err.trimmingCharacters(in: .whitespacesAndNewlines))
            await self.load()
        }
    }

    func downloadSpeechModel() {
        write { [weak self] in await self?.download() }
    }

    /// Fetch the configured speech model's files (never loading a second copy next to the
    /// running one), then restart dictum so it loads them.
    @discardableResult
    private func download() async -> Bool {
        downloading = true
        show("Downloading the speech model…")
        let result = await DictumCLI.run(["warmup", "--download-only"], online: true)
        downloading = false
        await load()
        if result.status == 0 {
            show("Speech model ready")
            restartNow()
        } else {
            show("The download didn't finish. Check the internet connection and try again.")
        }
        return result.status == 0
    }

    func tryAgain() {
        failure = nil
        supervisor?.start()
    }

    func copy(_ text: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
        show("Copied")
    }

    func openConfigFile() {
        NSWorkspace.shared.open(URL(fileURLWithPath: "\(home)/.config/dictum/config.toml"))
    }

    func show(_ message: String) {
        toastID += 1
        let id = toastID
        withAnimation(.easeOut(duration: 0.2)) { toast = message }
        DispatchQueue.main.asyncAfter(deadline: .now() + 3.2) { [weak self] in
            guard let self, self.toastID == id else { return }
            withAnimation(.easeIn(duration: 0.25)) { self.toast = nil }
        }
    }
}
