import AppKit
import SwiftUI

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    let preview: Bool
    let snapshotDir: String?
    let supervisor: Supervisor?
    let model: DictumModel
    private var window: NSWindow?
    private var signalSources: [DispatchSourceSignal] = []

    init(preview: Bool, snapshotDir: String?) {
        self.preview = preview
        self.snapshotDir = snapshotDir
        self.supervisor = preview ? nil : Supervisor()
        self.model = DictumModel(supervisor: supervisor)
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        if let dir = snapshotDir {
            Snapshot.run(model: model, to: dir)
            return
        }
        listenForSignals()
        NSApp.mainMenu = Self.mainMenu()
        if let supervisor {
            supervisor.onRunningChange = { [weak model] running in
                Task { @MainActor in model?.childRunning(running) }
            }
            supervisor.onGiveUp = { [weak self] why in
                Task { @MainActor in
                    self?.model.failure = why
                    self?.showWindow()          // the window says why, with Try Again
                }
            }
            if model.switchStore.get() != nil {
                // the last run quit in the middle of a speech-model download: settle that before
                // dictum starts, or it would load a model that is not on this Mac
                Task { @MainActor in
                    let message = await model.settleInterruptedSpeechSwitch()
                    supervisor.start()
                    if let message {
                        showWindow()
                        model.show(message)
                    }
                }
            } else {
                supervisor.start()
            }
        }
        NotificationCenter.default.addObserver(forName: NSApplication.didBecomeActiveNotification,
                                               object: nil, queue: .main) { [weak model] _ in
            MainActor.assumeIsolated { model?.refreshPermissions() }   // back from System Settings
        }
        if preview || shouldOpenAtLaunch() { showWindow() }
    }

    /// Opened from Finder, Spotlight or the Dock while it's already running.
    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        showWindow()
        return true
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { preview }

    /// Quit from the Dock, the app menu, ⌘Q or a restart: take dictum along, or it would keep
    /// running on its own and a reopened Dictum would start a second one.
    func applicationWillTerminate(_ notification: Notification) {
        supervisor?.stopAndWait(3)
    }

    /// The menus a window needs while it's open: ⌘C/⌘V/⌘A in its fields, ⌘W, ⌘Q.
    static func mainMenu() -> NSMenu {
        let main = NSMenu()
        func submenu(_ title: String, _ items: [NSMenuItem]) -> NSMenuItem {
            let holder = NSMenuItem()
            let menu = NSMenu(title: title)
            items.forEach(menu.addItem)
            holder.submenu = menu
            main.addItem(holder)
            return holder
        }
        func item(_ title: String, _ action: Selector?, _ key: String, _ mods: NSEvent.ModifierFlags = .command) -> NSMenuItem {
            let i = NSMenuItem(title: title, action: action, keyEquivalent: key)
            i.keyEquivalentModifierMask = mods
            return i
        }
        _ = submenu("Dictum", [
            item("About Dictum", #selector(NSApplication.orderFrontStandardAboutPanel(_:)), ""),
            .separator(),
            item("Hide Dictum", #selector(NSApplication.hide(_:)), "h"),
            item("Hide Others", #selector(NSApplication.hideOtherApplications(_:)), "h", [.command, .option]),
            .separator(),
            item("Quit Dictum", #selector(NSApplication.terminate(_:)), "q"),
        ])
        _ = submenu("Edit", [
            item("Undo", Selector(("undo:")), "z"),
            item("Redo", Selector(("redo:")), "z", [.command, .shift]),
            .separator(),
            item("Cut", #selector(NSText.cut(_:)), "x"),
            item("Copy", #selector(NSText.copy(_:)), "c"),
            item("Paste", #selector(NSText.paste(_:)), "v"),
            item("Select All", #selector(NSText.selectAll(_:)), "a"),
        ])
        let window = submenu("Window", [
            item("Close", #selector(NSWindow.performClose(_:)), "w"),
            item("Minimize", #selector(NSWindow.performMiniaturize(_:)), "m"),
        ])
        NSApp.windowsMenu = window.submenu
        return main
    }

    /// Opens by itself when something needs setting up, and the first time this build runs.
    /// Otherwise (for example at login) Dictum starts quietly in the menu bar.
    private func shouldOpenAtLaunch() -> Bool {
        let build = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "1"
        let seenKey = "windowShownForBuild"
        let firstTime = UserDefaults.standard.string(forKey: seenKey) != build
        UserDefaults.standard.set(build, forKey: seenKey)
        return firstTime || !Permissions.current().requiredGranted
    }

    func showWindow() {
        if window == nil {
            let w = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 900, height: 620),
                             styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
                             backing: .buffered, defer: false)
            w.title = "Dictum"
            w.titlebarAppearsTransparent = true
            w.toolbarStyle = .unified
            w.isReleasedWhenClosed = false
            w.contentViewController = NSHostingController(rootView: MainView(model: model))
            w.setContentSize(NSSize(width: 900, height: 620))
            w.minSize = NSSize(width: 780, height: 540)
            w.center()
            w.setFrameAutosaveName("DictumMainWindow")
            w.delegate = self
            window = w
        }
        NSApp.setActivationPolicy(.regular)      // a Dock icon and ⌘-Tab while the window is open
        window?.makeKeyAndOrderFront(nil)
        NSApp.activate()
        model.windowOpened()
    }

    func windowWillClose(_ notification: Notification) {
        model.windowClosed()
        NSApp.setActivationPolicy(.accessory)
    }

    private func listenForSignals() {
        let queue = DispatchQueue(label: "dictum.signals")
        let supervisor = self.supervisor
        for sig in [SIGTERM, SIGINT, SIGHUP] {
            signal(sig, SIG_IGN)
            let src = DispatchSource.makeSignalSource(signal: sig, queue: queue)
            src.setEventHandler {
                log("got signal \(sig), stopping dictum")
                supervisor?.stopAndWait(3)
                exit(0)  // the child quits on the SIGINT stopAndWait sent; don't restart it
            }
            src.resume()
            signalSources.append(src)
        }
        // dictum's menu → "Open Dictum…"
        signal(SIGUSR1, SIG_IGN)
        let open = DispatchSource.makeSignalSource(signal: SIGUSR1, queue: .main)
        open.setEventHandler { [weak self] in MainActor.assumeIsolated { self?.showWindow() } }
        open.resume()
        signalSources.append(open)
    }
}
