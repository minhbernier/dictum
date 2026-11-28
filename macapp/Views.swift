import AppKit
import SwiftUI

enum Page: String, CaseIterable, Identifiable {
    case home, setup, settings, dictionary, history
    var id: String { rawValue }
    var title: String { rawValue.capitalized }
    var symbol: String {
        switch self {
        case .home: return "house"
        case .setup: return "checklist"
        case .settings: return "gearshape"
        case .dictionary: return "character.book.closed"
        case .history: return "clock.arrow.circlepath"
        }
    }
}

struct MainView: View {
    @ObservedObject var model: DictumModel
    @State private var page: Page?

    init(model: DictumModel, page: Page = .home) {
        self.model = model
        _page = State(initialValue: page)
    }

    var body: some View {
        NavigationSplitView {
            List(selection: $page) {
                ForEach(Page.allCases) { p in
                    Label(p.title, systemImage: p.symbol)
                        .badge(p == .setup ? model.setupIssueCount : 0)
                        .tag(p)
                }
            }
            .navigationSplitViewColumnWidth(min: 170, ideal: 190, max: 240)
        } detail: {
            Group {
                switch page ?? .home {
                case .home: HomePage(model: model, page: $page)
                case .setup: SetupPage(model: model)
                case .settings: SettingsPage(model: model)
                case .dictionary: DictionaryPage(model: model)
                case .history: HistoryPage(model: model)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .overlay(alignment: .bottom) { Toast(text: model.toast) }
        }
        .frame(minWidth: 780, minHeight: 540)
    }
}

// MARK: - Pieces

struct Card<Content: View>: View {
    @ViewBuilder var content: Content
    var body: some View {
        content
            .padding(16)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: 12, style: .continuous)
                .fill(Color(nsColor: .controlBackgroundColor)))
            .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(Color.primary.opacity(0.07)))
    }
}

struct Keycap: View {
    let label: String
    var body: some View {
        Text(label)
            .font(.system(size: 12, weight: .semibold, design: .rounded))
            .padding(.horizontal, 9)
            .padding(.vertical, 4)
            .background(RoundedRectangle(cornerRadius: 5, style: .continuous)
                .fill(Color(nsColor: .windowBackgroundColor))
                .shadow(color: .black.opacity(0.18), radius: 0.5, y: 1))
            .overlay(RoundedRectangle(cornerRadius: 5, style: .continuous)
                .strokeBorder(Color.primary.opacity(0.14)))
    }
}

struct Toast: View {
    let text: String?
    var body: some View {
        if let text {
            Text(text)
                .font(.callout)
                .padding(.horizontal, 14)
                .padding(.vertical, 8)
                .background(.regularMaterial, in: Capsule())
                .overlay(Capsule().strokeBorder(Color.primary.opacity(0.08)))
                .shadow(color: .black.opacity(0.15), radius: 10, y: 3)
                .padding(.bottom, 18)
                .transition(.move(edge: .bottom).combined(with: .opacity))
        }
    }
}

/// A page title inside a grouped Form's first section header, so it scrolls with the form.
struct FormTitle: View {
    let title: String
    let subtitle: String
    let section: String
    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            PageTitle(title: title, subtitle: subtitle)
                .foregroundStyle(.primary)
                .textCase(nil)
            Text(section)
        }
        .padding(.top, 8)
    }
}

struct PageTitle: View {
    let title: String
    let subtitle: String
    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(title).font(.system(size: 22, weight: .semibold))
            Text(subtitle).font(.body).fontWeight(.regular).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

enum Format {
    static func count(_ n: Int) -> String { n.formatted(.number) }

    static func duration(_ seconds: Double) -> String {
        let minutes = Int((seconds / 60).rounded())
        if minutes < 1 { return "\(Int(seconds.rounded())) s" }
        if minutes < 60 { return "\(minutes) min" }
        let h = minutes / 60, m = minutes % 60
        return m == 0 ? "\(h) h" : "\(h) h \(m) min"
    }

    static func ago(_ date: Date) -> String {
        let f = RelativeDateTimeFormatter()
        f.unitsStyle = .short
        return f.localizedString(for: date, relativeTo: Date())
    }

    static func speech(_ backend: String) -> String {
        switch backend {
        case "fluid": return "Fluid Speech Pro · 25 languages"
        case "fluid-clean": return "Fluid Speech Pro · also drops fillers"
        case "parakeet": return "Parakeet · English only"
        case "parakeet-ane": return "Parakeet on the Neural Engine (set in the config file)"
        case "apple": return "Apple's speech engine (set in the config file)"
        case "whispercpp": return "Whisper (set in the config file)"
        default: return backend
        }
    }
}

// MARK: - Home

struct HomePage: View {
    @ObservedObject var model: DictumModel
    @Binding var page: Page?

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 22) {
                header
                if let failure = model.failure {
                    Card {
                        HStack(alignment: .top, spacing: 12) {
                            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.red)
                            Text(failure).fixedSize(horizontal: false, vertical: true)
                            Spacer()
                            Button("Try Again") { model.tryAgain() }
                        }
                    }
                }
                howTo
                if let stats = model.data?.stats, stats.dictations > 0 {
                    statsGrid(stats)
                }
                recent
            }
            .padding(.horizontal, 32)
            .padding(.top, 30)
            .padding(.bottom, 40)
            .frame(maxWidth: 820, alignment: .leading)
        }
    }

    private var status: (Color, String) {
        if model.failure != nil { return (.red, "Stopped") }
        if !model.permissions.requiredGranted { return (.orange, "Needs a permission — see Setup") }
        if model.data?.speech.downloaded == false { return (.orange, "Needs its speech model — see Setup") }
        if model.isPreview { return (.green, "Preview") }
        if model.running { return (.green, "On. Hold \(model.hotkeyLabel) and talk.") }
        return (.secondary, "Starting…")
    }

    private var header: some View {
        HStack(spacing: 16) {
            Image(nsImage: IconArt.image(size: 128))
                .resizable()
                .frame(width: 64, height: 64)
            VStack(alignment: .leading, spacing: 5) {
                Text("Dictum").font(.system(size: 28, weight: .semibold))
                HStack(spacing: 7) {
                    Circle().fill(status.0).frame(width: 8, height: 8)
                    Text(status.1).foregroundStyle(.secondary)
                }
            }
            Spacer()
        }
    }

    private var howTo: some View {
        Card {
            HStack(alignment: .top, spacing: 26) {
                tip("Hold, talk, let go. The text appears where you're typing.") {
                    Keycap(label: model.hotkeyLabel)
                }
                if model.isOn("hands_free") {
                    tip("Double-tap to talk hands-free. Tap again to stop.") {
                        HStack(spacing: 3) { Keycap(label: model.hotkeyLabel); Keycap(label: model.hotkeyLabel) }
                    }
                }
                if model.isOn("press_enter") {
                    tip("End with “press enter” to send it.") {
                        Image(systemName: "return").font(.system(size: 15, weight: .semibold)).frame(height: 22)
                    }
                }
            }
        }
    }

    private func tip<Icon: View>(_ text: String, @ViewBuilder icon: () -> Icon) -> some View {
        VStack(alignment: .leading, spacing: 9) {
            icon()
            Text(text).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    /// Columns for the stats tiles: one row for up to five, two even rows for six, so no tile
    /// sits alone on a row of its own.
    static func statsColumns(_ tiles: Int) -> Int {
        tiles <= 5 ? max(tiles, 1) : (tiles + 1) / 2
    }

    /// The streak and the edit rate, when the stats have them: (value, label) per tile.
    static func extraTiles(_ s: AppData.Stats) -> [(String, String)] {
        var tiles: [(String, String)] = []
        if let streak = s.streak, streak.current > 0 {
            tiles.append((Format.count(streak.current), streak.current == 1 ? "day in a row" : "days in a row"))
        }
        if let edits = s.editRate {
            tiles.append(("\(Int((edits.rate * 100).rounded()))%", "edited by hand after pasting"))
        }
        return tiles
    }

    static func editCaption(_ s: AppData.Stats) -> String? {
        guard let edits = s.editRate else { return nil }
        return "You changed \(edits.edited) of the \(edits.checked) dictations Dictum could check by hand after pasting."
    }

    private func statsGrid(_ s: AppData.Stats) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Last 7 days").font(.headline)
            LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 12, alignment: .top), count: Self.statsColumns(4 + Self.extraTiles(s).count)), spacing: 12) {
                tile(Format.count(s.dictations), "dictations")
                tile(Format.count(s.words ?? 0), "words")
                tile(s.wordsPerMinute.map { "\(Int($0.rounded()))" } ?? "–", "words a minute")
                tile(s.timeSavedSeconds.map(Format.duration) ?? "–", "saved over typing")
                ForEach(Array(Self.extraTiles(s).enumerated()), id: \.offset) { _, t in tile(t.0, t.1) }
            }
            if let wait = s.wait?.p50 {
                Text("Your text usually lands \(String(format: "%.1f", wait)) s after you let go.")
                    .font(.callout).foregroundStyle(.secondary)
            }
            if let caption = Self.editCaption(s) {
                Text(caption).font(.callout).foregroundStyle(.secondary)
            }
        }
    }

    private func tile(_ value: String, _ label: String) -> some View {
        Card {
            VStack(alignment: .leading, spacing: 3) {
                Text(value)
                    .font(.system(size: 26, weight: .semibold, design: .rounded))
                    .monospacedDigit()
                    .lineLimit(1)
                    .minimumScaleFactor(0.6)
                Text(label).font(.callout).foregroundStyle(.secondary)
            }
            .frame(minHeight: 68, alignment: .topLeading)       // one height for every tile, one- or two-line label
        }
    }

    @ViewBuilder private var recent: some View {
        let items = Array((model.data?.recent ?? []).prefix(4))
        if !items.isEmpty {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Text("Recent").font(.headline)
                    Spacer()
                    Button("See all") { page = .history }.buttonStyle(.link)
                }
                Card {
                    VStack(alignment: .leading, spacing: 0) {
                        ForEach(Array(items.enumerated()), id: \.element.id) { i, d in
                            if i > 0 { Divider().padding(.vertical, 10) }
                            DictationRow(dictation: d, lines: 2) { model.copy(d.text) }
                        }
                    }
                }
            }
        } else if model.data != nil {
            Card {
                Label("Your dictations show up here. Hold \(model.hotkeyLabel) in any app and say something.",
                      systemImage: "waveform")
                    .foregroundStyle(.secondary)
            }
        }
    }
}

struct DictationRow: View {
    let dictation: AppData.Dictation
    var lines: Int = 3
    let onCopy: () -> Void

    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            VStack(alignment: .leading, spacing: 4) {
                Text(dictation.text)
                    .lineLimit(lines)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                Text("\(dictation.app.isEmpty ? "Unknown app" : dictation.app) · \(Format.ago(dictation.date))")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Button(action: onCopy) { Image(systemName: "doc.on.doc") }
                .buttonStyle(.borderless)
                .help("Copy")
        }
    }
}

// MARK: - Setup

struct SetupPage: View {
    @ObservedObject var model: DictumModel

    var body: some View {
        Form {
            Section {
                ForEach(Privacy.allCases) { kind in
                    permissionRow(kind)
                }
            } header: {
                FormTitle(title: "Setup", subtitle: "What Dictum needs from macOS, and whether it's in place.",
                          section: "Permissions")
            } footer: {
                Text("macOS asks once for each. Once the three Dictum needs are allowed it restarts by itself; after allowing Screen Recording, restart Dictum below.")
            }
            if model.hotkey == "fn" {
                Section("Keyboard") {
                    LabeledContent {
                        if model.permissions.fnKeyFree { allowed("Done") } else {
                            Button("Open Keyboard Settings") {
                                NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.Keyboard-Settings.extension")!)
                            }
                        }
                    } label: {
                        row("Press 🌐 key to: Do Nothing",
                            model.permissions.fnKeyTaken
                                ? "Set to something else now, so holding fn may also open it."
                                : "Recommended if holding fn ever opens the emoji picker.",
                            "globe")
                    }
                }
            }
            if let speech = model.data?.speech {
                Section("Speech model") {
                    LabeledContent {
                        if speech.downloaded == true { allowed("On this Mac") } else if model.downloading {
                            HStack(spacing: 8) { ProgressView().controlSize(.small); Text("Downloading…").foregroundStyle(.secondary) }
                        } else if speech.downloaded == false {
                            Button("Download (\(speech.sizeGb.map { String(format: "%.1f", $0) } ?? "?") GB)") {
                                model.downloadSpeechModel()
                            }
                        } else {
                            Text("Set in the config file").foregroundStyle(.secondary)
                        }
                    } label: {
                        row(speech.name, "Turns your voice into words, on this Mac. Audio never leaves it.", "waveform")
                    }
                }
            }
            if let cleanup = model.data?.cleanup {
                Section {
                    if cleanup["rules"] != nil {
                        cleanupRow("Rules only", cleanup["rules"], "list.bullet.rectangle", plain: true)
                    }
                    if Self.showsLocalRow(cleanup) {
                        cleanupRow("On this Mac", cleanup["local"], "desktopcomputer")
                    }
                    if model.text("cleanup_backend") == "max" {
                        cleanupRow("Claude Code, as backup", cleanup["claude"], "sparkles")
                    }
                    if model.text("cleanup_backend") == "api" {
                        cleanupRow("Claude API, as backup", cleanup["api"], "key")
                    }
                } header: {
                    Text("Cleanup")
                } footer: {
                    Text("Cleanup turns raw speech into text you'd have typed. Without it, Dictum still tidies by rules.")
                }
            }
            Section {
                HStack {
                    Text(model.isPreview ? "Preview: no Dictum is running." : (model.running ? "Dictum is running." : "Dictum is starting…"))
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button("Restart Dictum") { model.restartNow() }
                }
            }
        }
        .formStyle(.grouped)
    }

    private func permissionRow(_ kind: Privacy) -> some View {
        LabeledContent {
            if model.permissions.granted[kind] == true { allowed("Allowed") } else {
                Button("Allow…") { kind.ask() }
            }
        } label: {
            row(kind.title, kind.why, kind.symbol)
        }
    }

    enum CleanupRowState { case ready, warning, notInUse }

    /// A path that works is Ready. One that doesn't is a warning only while no path works; once
    /// another does the cleanup (rules only included) it is just not in use.
    static func cleanupRowState(_ path: AppData.CleanupPath?, problem: Bool) -> CleanupRowState {
        if path?.ready == true { return .ready }
        return problem ? .warning : .notInUse
    }

    private func cleanupRow(_ title: String, _ path: AppData.CleanupPath?, _ symbol: String, plain: Bool = false) -> some View {
        LabeledContent {
            switch Self.cleanupRowState(path, problem: model.cleanupProblem) {
            case .ready: allowed("Ready")
            case .warning: Image(systemName: "exclamationmark.circle").foregroundStyle(.orange)
            case .notInUse: Text("Not in use").foregroundStyle(.secondary)       // another path does the cleanup
            }
        } label: {
            row(title, plain ? Self.sentence(path?.detail ?? "") : Self.say(path), symbol)
        }
    }

    private static func sentence(_ text: String) -> String { text.prefix(1).uppercased() + text.dropFirst() }

    /// With no model on this Mac, dictum's "local" entry says what its "rules" entry says, so
    /// the rules row says it once and the "On this Mac" row is left out.
    static func showsLocalRow(_ cleanup: [String: AppData.CleanupPath]) -> Bool {
        guard let rules = cleanup["rules"] else { return true }
        return cleanup["local"]?.detail != rules.detail
    }

    /// doctor's wording, shortened for a row: "OK (gemma4:e4b-mlx)" → "gemma4:e4b-mlx".
    static func say(_ path: AppData.CleanupPath?) -> String {
        guard let detail = path?.detail else { return "" }
        if path?.ready == true, let open = detail.firstIndex(of: "("), let close = detail.lastIndex(of: ")") {
            let inside = detail[detail.index(after: open)..<close]
            return detail.hasPrefix("OK if Claude Code is logged in") ? "Uses your own Claude Code login" : String(inside)
        }
        var text = detail.replacingOccurrences(of: "not ready: ", with: "")
        if text.hasPrefix("off") { text = "Off" }
        return text.prefix(1).uppercased() + text.dropFirst()
    }

    private func row(_ title: String, _ detail: String, _ symbol: String) -> some View {
        Label {
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                Text(LocalizedStringKey(detail)).font(.caption).foregroundStyle(.secondary)
            }
        } icon: {
            Image(systemName: symbol).foregroundStyle(Color.accentColor)
        }
    }

    private func allowed(_ text: String) -> some View {
        Label(text, systemImage: "checkmark.circle.fill")
            .foregroundStyle(.green)
            .labelStyle(.titleAndIcon)
    }
}

// MARK: - Settings

struct SettingsPage: View {
    @ObservedObject var model: DictumModel
    static let restartNote = "A change restarts Dictum in the background, which takes a few seconds. A dictation in progress finishes first."
    static let formattingNote = "Text that arrives live, as you talk, skips these rules."

    /// On a Mac with no cleanup model and cleanup kept on this Mac, the one line that says so and
    /// which switches below do nothing yet. The level (Full and Light differ only in what a model
    /// is told) and reading words on screen (they are given to the model) need a model. Where
    /// Cleanup runs allows Claude, a model-less Mac still gets cleanup from it, so there is no
    /// note; "Clean up while you talk" and the formatting switches work on rules.
    static func cleanupNote(_ data: AppData?) -> String? {
        guard let data, data.localModel == "", data.settings["cleanup_backend"]?.text == "local" else { return nil }
        return "Cleanup runs by rules only on this Mac: the Full and Light levels and reading words on screen only take effect once a model is added. See Setup."
    }

    var body: some View {
        Form {
            Section {
                picker("Hold to talk", "hotkey")
                picker("Text arrives", "typing")
                Toggle("Double-tap the key to talk hands-free", isOn: flag("hands_free"))
                Toggle("End with “press enter” to send", isOn: flag("press_enter"))
                Toggle("Hold Shift to paste as heard", isOn: flag("raw_shift"))
                Toggle("Write without a selection", isOn: flag("generate"))
            } header: {
                FormTitle(title: "Settings", subtitle: Self.restartNote,
                          section: "Dictation")
            }
            Section("Speech") {
                picker("Speech model", "speech")
                if model.downloading {
                    HStack(spacing: 8) {
                        ProgressView().controlSize(.small)
                        Text("Downloading the speech model. Dictum switches to it when it is on this Mac.")
                            .foregroundStyle(.secondary)
                    }
                }
            }
            Section {
                picker("Cleanup level", "cleanup_level")
                Toggle("Clean up what you say", isOn: flag("cleanup"))
                picker("Cleanup runs", "cleanup_backend")
                    .disabled(!model.isOn("cleanup"))
                Toggle("Clean up while you talk", isOn: flag("in_parts"))
                    .disabled(!model.isOn("cleanup"))
                Toggle("Read words on screen to spell names", isOn: flag("read_screen"))
            } header: {
                Text("Cleanup")
            } footer: {
                if let note = Self.cleanupNote(model.data) { Text(note) }
            }
            Section {
                Toggle("Money, percent, decimals", isOn: flag("fmt_symbols"))
                Toggle("Times", isOn: flag("fmt_times"))
                Toggle("Dates", isOn: flag("fmt_dates"))
                Toggle("Numbered lists", isOn: flag("fmt_lists"))
                Toggle("Email greeting, sign-off", isOn: flag("fmt_email_layout"))
                Toggle("Spoken punctuation", isOn: flag("fmt_spoken_punctuation"))
                Toggle("File names, emails, web addresses", isOn: flag("fmt_technical"))
            } header: {
                Text("Formatting")
            } footer: {
                Text(Self.formattingNote)
            }
            Section("Indicator, sound and menu") {
                Toggle("Show the indicator while you talk", isOn: flag("overlay"))
                Toggle("Show the words it hears", isOn: flag("overlay_words"))
                    .disabled(!model.isOn("overlay"))
                picker("Indicator position", "pill_position")
                    .disabled(!model.isOn("overlay"))
                Picker(selection: choice("theme")) {
                    ForEach(model.data?.choices["theme"] ?? [], id: \.self) { Text($0.capitalized).tag($0) }
                } label: {
                    HStack(spacing: 10) {
                        Text("Indicator colour")
                        ThemeSwatch(theme: model.text("theme"))
                    }
                }
                Toggle("Sounds", isOn: flag("sounds"))
                Toggle("Mute other audio while you dictate", isOn: flag("mute"))
                Toggle("Warn about a quiet or Bluetooth microphone", isOn: flag("mic_warnings"))
                Toggle("Show the past 7 days in the menu", isOn: flag("menu_stats"))
            }
            Section {
                Toggle("Keep the microphone on between dictations", isOn: flag("keep_mic_on"))
                Toggle("Keep a history of dictations", isOn: flag("history"))
                Toggle("Keep the last recording until it's pasted", isOn: keepFlag)
                    .disabled(!model.keepsRecordingSwitchEnabled)
            } header: {
                Text("Privacy")
            } footer: {
                Text("With the microphone off between dictations, macOS shows it in use only while you dictate. History and the last recording stay on this Mac. Turning History off deletes every saved dictation and recording right away and saves no more, so Paste Last, Retry Last Recording and Redo Last As have nothing to work from. Keeping the last recording until it's pasted needs History on: with History off, a dictation that fails or a crash loses its audio.")
            }
            Section {
                HStack {
                    Text(Self.restartNote)
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button("Open Config File") { model.openConfigFile() }
                }
            }
        }
        .formStyle(.grouped)
        .disabled(model.data == nil)
    }

    private func picker(_ title: String, _ key: String) -> some View {
        Picker(title, selection: choice(key)) {
            ForEach(model.data?.choices[key] ?? [], id: \.self) { Text(label(key, $0)).tag($0) }
        }
    }

    /// What each value is called in the window; a value set by hand in the config shows as is.
    private func label(_ key: String, _ value: String) -> String {
        switch (key, value) {
        case ("hotkey", "fn"): return "fn (🌐)"
        case ("hotkey", "right_cmd"): return "Right ⌘"
        case ("typing", "paste"): return "When you let go"
        case ("typing", "live"): return "Live, as you talk (beta)"
        case ("cleanup_level", "full"): return "Full"
        case ("cleanup_level", "light"): return "Light (misheard words only)"
        case ("cleanup_level", "raw"): return "Raw (no AI)"
        case ("pill_position", "bottom"): return "Bottom"
        case ("pill_position", "top"): return "Top"
        case ("cleanup_backend", "local"): return "On this Mac only"
        case ("cleanup_backend", "max"): return "On this Mac, then Claude Code"
        case ("cleanup_backend", "api"): return "On this Mac, then the Claude API"
        case ("speech", _):
            let option = model.data?.speech.options?[value]
            guard option?.downloaded == false, let gb = option?.sizeGb else { return Format.speech(value) }
            return Format.speech(value) + " · \(String(format: "%.1f", gb)) GB to download"
        default: return value
        }
    }

    private func flag(_ key: String) -> Binding<Bool> {
        Binding(get: { model.isOn(key) }, set: { model.set(key, $0 ? "true" : "false") })
    }

    /// Off while History is off, whatever is stored: nothing is kept then.
    private var keepFlag: Binding<Bool> {
        Binding(get: { model.keepsLastRecording }, set: { model.set("crash_recovery", $0 ? "true" : "false") })
    }

    private func choice(_ key: String) -> Binding<String> {
        Binding(get: { model.text(key) }, set: { model.set(key, $0) })
    }
}

struct ThemeSwatch: View {
    let theme: String
    static let colours: [String: [Color]] = [
        "aurora": [Color(red: 0.36, green: 0.90, blue: 1.00), Color(red: 0.45, green: 0.58, blue: 1.00),
                   Color(red: 0.72, green: 0.47, blue: 1.00), Color(red: 1.00, green: 0.45, blue: 0.76)],
        "ember": [Color(red: 1.00, green: 0.86, blue: 0.40), Color(red: 1.00, green: 0.62, blue: 0.30),
                  Color(red: 1.00, green: 0.40, blue: 0.42), Color(red: 0.98, green: 0.36, blue: 0.72)],
        "mint": [Color(red: 0.55, green: 1.00, blue: 0.72), Color(red: 0.30, green: 0.92, blue: 0.80),
                 Color(red: 0.28, green: 0.78, blue: 1.00), Color(red: 0.45, green: 0.60, blue: 1.00)],
        "mono": [.white, Color(white: 0.75)],
    ]

    var body: some View {
        Capsule()
            .fill(LinearGradient(colors: Self.colours[theme] ?? [.gray], startPoint: .leading, endPoint: .trailing))
            .frame(width: 46, height: 10)
            .overlay(Capsule().strokeBorder(Color.primary.opacity(0.12)))
    }
}

// MARK: - Dictionary

struct DictionaryPage: View {
    @ObservedObject var model: DictumModel
    @State private var term = ""
    @State private var heard = ""
    @State private var search = ""

    private var terms: [AppData.Term] {
        let all = model.data?.dictionary ?? []
        guard !search.isEmpty else { return all }
        return all.filter { $0.term.localizedCaseInsensitiveContains(search)
            || $0.heard.contains { $0.localizedCaseInsensitiveContains(search) } }
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                PageTitle(title: "Dictionary",
                          subtitle: "Names and words Dictum should spell your way. Add what it mishears one as, and it fixes that too. Changes apply to your next dictation.")
                HStack(spacing: 8) {
                    TextField("Word or name", text: $term)
                        .frame(maxWidth: 220)
                    TextField("Misheard as (optional; separate with commas)", text: $heard)
                    Button("Add") { add() }
                        .keyboardShortcut(.defaultAction)
                        .disabled(term.trimmingCharacters(in: .whitespaces).isEmpty)
                }
                .textFieldStyle(.roundedBorder)
                if terms.isEmpty {
                    ContentUnavailableView(search.isEmpty ? "No words yet" : "Nothing matches “\(search)”",
                                           systemImage: "character.book.closed",
                                           description: Text(search.isEmpty ? "Add a name above, or fix a word by hand after dictating and Dictum learns it." : ""))
                        .frame(maxWidth: .infinity, minHeight: 220)
                } else {
                    Text(search.isEmpty ? "\(terms.count) words" : "\(terms.count) of \(model.data?.dictionary.count ?? 0) words")
                        .font(.callout).foregroundStyle(.secondary)
                    Card {
                        LazyVStack(alignment: .leading, spacing: 0) {
                            ForEach(Array(terms.enumerated()), id: \.element.id) { i, t in
                                if i > 0 { Divider().padding(.vertical, 9) }
                                row(t)
                            }
                        }
                    }
                }
            }
            .padding(.horizontal, 32)
            .padding(.top, 30)
            .padding(.bottom, 40)
            .frame(maxWidth: 820, alignment: .leading)
        }
        .searchable(text: $search, placement: .toolbar, prompt: "Search words")
    }

    private func row(_ t: AppData.Term) -> some View {
        HStack(spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text(t.term).fontWeight(.medium)
                if !t.heard.isEmpty {
                    Text("heard as " + t.heard.joined(separator: ", "))
                        .font(.callout).foregroundStyle(.secondary)
                }
            }
            Spacer()
            Button { model.remove(t.term) } label: { Image(systemName: "minus.circle") }
                .buttonStyle(.borderless)
                .help("Remove “\(t.term)”")
        }
    }

    private func add() {
        let word = term.trimmingCharacters(in: .whitespaces)
        let misheard = heard.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        guard !word.isEmpty else { return }
        model.teach(word, heard: misheard)
        term = ""
        heard = ""
    }
}

// MARK: - History

struct HistoryPage: View {
    @ObservedObject var model: DictumModel
    @State private var search = ""

    private var items: [AppData.Dictation] {
        let all = model.data?.recent ?? []
        guard !search.isEmpty else { return all }
        return all.filter { $0.text.localizedCaseInsensitiveContains(search) || $0.app.localizedCaseInsensitiveContains(search) }
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                PageTitle(title: "History",
                          subtitle: "Your latest dictations, newest first. They stay on this Mac.")
                if model.data != nil && !model.isOn("history") {
                    ContentUnavailableView("History is off", systemImage: "clock.badge.xmark",
                                           description: Text("Turn it on under Settings → Privacy."))
                        .frame(maxWidth: .infinity, minHeight: 220)
                } else if items.isEmpty {
                    ContentUnavailableView(search.isEmpty ? "No dictations yet" : "Nothing matches “\(search)”",
                                           systemImage: "waveform",
                                           description: Text(search.isEmpty ? "Hold \(model.hotkeyLabel) in any app and talk. What you say shows up here." : ""))
                        .frame(maxWidth: .infinity, minHeight: 220)
                } else {
                    Card {
                        LazyVStack(alignment: .leading, spacing: 0) {
                            ForEach(Array(items.enumerated()), id: \.element.id) { i, d in
                                if i > 0 { Divider().padding(.vertical, 10) }
                                DictationRow(dictation: d, lines: 4) { model.copy(d.text) }
                            }
                        }
                    }
                }
            }
            .padding(.horizontal, 32)
            .padding(.top, 30)
            .padding(.bottom, 40)
            .frame(maxWidth: 820, alignment: .leading)
        }
        .searchable(text: $search, placement: .toolbar, prompt: "Search dictations")
    }
}

// MARK: - Drawing the window without showing it (--snapshot), to check how it looks

@MainActor
enum Snapshot {
    static func run(model: DictumModel, to dir: String) {
        try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        if let icon = IconArt.png(pixels: 512) {
            try? icon.write(to: URL(fileURLWithPath: dir).appendingPathComponent("icon.png"))
        }
        Task { @MainActor in
            await model.load()
            for appearance in [NSAppearance.Name.aqua, .darkAqua] {
                for page in Page.allCases {
                    let window = NSWindow(contentRect: NSRect(x: -10000, y: -10000, width: 900, height: 620),
                                          styleMask: [.titled, .closable, .resizable, .fullSizeContentView],
                                          backing: .buffered, defer: false)
                    window.appearance = NSAppearance(named: appearance)
                    window.titlebarAppearsTransparent = true
                    window.toolbarStyle = .unified
                    window.contentViewController = NSHostingController(rootView: MainView(model: model, page: page))
                    window.setContentSize(NSSize(width: 900, height: 620))
                    window.orderFrontRegardless()
                    try? await Task.sleep(nanoseconds: page == .dictionary || page == .history ? 3_000_000_000 : 900_000_000)
                    if let image = capture(window) {
                        let name = "\(page.rawValue)\(appearance == .darkAqua ? "-dark" : "").png"
                        try? NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:])?
                            .write(to: URL(fileURLWithPath: dir).appendingPathComponent(name))
                    }
                    window.orderOut(nil)
                }
            }
            exit(0)
        }
    }

    /// The window server's picture of our own (off-screen) window. SwiftUI draws into layers
    /// that NSView.cacheDisplay leaves blank. CGWindowListCreateImage is deprecated, so it is
    /// looked up at run time; it is only used for these checks, never by the app itself.
    private static func capture(_ window: NSWindow) -> CGImage? {
        typealias Create = @convention(c) (CGRect, UInt32, UInt32, UInt32) -> Unmanaged<CGImage>?
        guard let lib = dlopen("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics", RTLD_NOW),
              let symbol = dlsym(lib, "CGWindowListCreateImage") else { return nil }
        let create = unsafeBitCast(symbol, to: Create.self)
        // including this window only; ignore framing; best resolution
        return create(.null, 1 << 3, UInt32(window.windowNumber), (1 << 0) | (1 << 3))?.takeRetainedValue()
    }
}
