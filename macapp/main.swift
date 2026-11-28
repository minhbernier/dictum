// Dictum.app: gives dictum its own TCC identity, keeps it running, and is the window you open.
//
// A bare-python LaunchAgent gets an all-zero mic with no prompt (Python.app has no mic grant and
// no usage string), so the old plist was useless. This bundle spawns the venv python as a CHILD:
// children inherit the launching app as their TCC "responsible process", so the mic/accessibility
// grants belong to Dictum.app and survive `uv sync` relinking the venv.
//
//   Dictum                      run dictum in the menu bar; opening the app again shows its window
//   Dictum --register-login     add Dictum.app to System Settings → General → Login Items
//   Dictum --unregister-login   remove it again
//   Dictum --preview            the window alone, with no dictum process behind it
//   Dictum --snapshot DIR       draw each page of the window into DIR as a PNG, then quit
//   Dictum --make-icon DIR      write the app icon as an .iconset folder (scripts/build-app.sh)
import AppKit
import ServiceManagement

let home = NSHomeDirectory()
let repo = (Bundle.main.object(forInfoDictionaryKey: "DictumRepo") as? String)
    .map { ($0 as NSString).expandingTildeInPath } ?? "\(home)/dictum"

func log(_ msg: String) {
    let line = "\(ISO8601DateFormatter().string(from: Date())) launcher: \(msg)\n"
    let url = URL(fileURLWithPath: "\(home)/Library/Logs/dictum-launcher.log")
    if let fh = try? FileHandle(forWritingTo: url) {
        fh.seekToEndOfFile()
        fh.write(line.data(using: .utf8)!)
        try? fh.close()
    } else {
        try? line.write(to: url, atomically: true, encoding: .utf8)
    }
}

/// The environment dictum runs with, from the app and from the window's own `dictum` calls.
func dictumEnvironment() -> [String: String] {
    var env = ProcessInfo.processInfo.environment
    env["HF_HUB_OFFLINE"] = "1"
    // LaunchServices hands apps a bare PATH; maxclean needs `claude` and the stack expects Homebrew.
    env["PATH"] = "\(home)/.local/bin:/opt/homebrew/bin:/usr/local/bin:" + (env["PATH"] ?? "/usr/bin:/bin:/usr/sbin:/sbin")
    env["DICTUM_APP"] = Bundle.main.bundlePath   // dictum looks for dictum-asr inside the app it runs from
    env["DICTUM_LAUNCHER_PID"] = String(getpid())   // dictum's "Open Dictum…" signals this process
    return env
}

let args = Array(CommandLine.arguments.dropFirst())
if args.contains("--register-login") || args.contains("--unregister-login") {
    let svc = SMAppService.mainApp
    do {
        if args.contains("--register-login") { try svc.register() } else { try svc.unregister() }
        print("login item status: \(svc.status.rawValue) (1 = enabled, 0 = not registered, 2 = needs approval)")
        exit(0)
    } catch {
        print("login item change failed: \(error)")
        exit(1)
    }
}

func value(after flag: String) -> String? {
    guard let i = args.firstIndex(of: flag), i + 1 < args.count else { return nil }
    return args[i + 1]
}

if let dir = value(after: "--make-icon") {
    exit(IconArt.writeIconset(to: dir) ? 0 : 1)
}

let snapshotDir = value(after: "--snapshot")
MainActor.assumeIsolated {          // top-level code runs on the main thread
    let app = NSApplication.shared
    let delegate = AppDelegate(preview: args.contains("--preview") || snapshotDir != nil, snapshotDir: snapshotDir)
    app.delegate = delegate
    app.setActivationPolicy(.accessory)     // a menu-bar app until its window opens
    app.run()                               // never returns, so the delegate stays alive
}
