import AppKit

/// The app icon, drawn in code so the repo holds no image: the pill's voice bars in its
/// "aurora" colours (overlay.py THEMES) on a dark rounded square, on Apple's icon grid.
enum IconArt {
    static let aurora: [NSColor] = [
        NSColor(srgbRed: 0.36, green: 0.90, blue: 1.00, alpha: 1),
        NSColor(srgbRed: 0.45, green: 0.58, blue: 1.00, alpha: 1),
        NSColor(srgbRed: 0.72, green: 0.47, blue: 1.00, alpha: 1),
        NSColor(srgbRed: 1.00, green: 0.45, blue: 0.76, alpha: 1),
    ]
    static let barHeights: [CGFloat] = [0.36, 0.64, 1.0, 0.64, 0.36]

    static func draw(in canvas: CGRect, _ ctx: CGContext) {
        let side = canvas.width
        let body = canvas.insetBy(dx: side * 100 / 1024, dy: side * 100 / 1024)   // 824 of 1024
        let radius = body.width * 0.2237
        let shape = CGPath(roundedRect: body, cornerWidth: radius, cornerHeight: radius, transform: nil)
        let space = CGColorSpace(name: CGColorSpace.sRGB)!

        // a soft drop shadow, as Apple's icons have
        ctx.saveGState()
        ctx.setShadow(offset: CGSize(width: 0, height: -side * 0.012), blur: side * 0.028,
                      color: NSColor.black.withAlphaComponent(0.32).cgColor)
        ctx.addPath(shape)
        ctx.setFillColor(NSColor(srgbRed: 0.07, green: 0.075, blue: 0.11, alpha: 1).cgColor)
        ctx.fillPath()
        ctx.restoreGState()

        // the body: deep blue-black, a little lighter at the top
        ctx.saveGState()
        ctx.addPath(shape)
        ctx.clip()
        let bodyGradient = CGGradient(colorsSpace: space, colors: [
            NSColor(srgbRed: 0.13, green: 0.14, blue: 0.22, alpha: 1).cgColor,
            NSColor(srgbRed: 0.045, green: 0.05, blue: 0.08, alpha: 1).cgColor,
        ] as CFArray, locations: [0, 1])!
        ctx.drawLinearGradient(bodyGradient, start: CGPoint(x: body.midX, y: body.maxY),
                               end: CGPoint(x: body.midX, y: body.minY), options: [])
        // a faint glow behind the bars
        let glow = CGGradient(colorsSpace: space, colors: [
            aurora[2].withAlphaComponent(0.30).cgColor, aurora[2].withAlphaComponent(0).cgColor,
        ] as CFArray, locations: [0, 1])!
        ctx.drawRadialGradient(glow, startCenter: CGPoint(x: body.midX, y: body.midY), startRadius: 0,
                               endCenter: CGPoint(x: body.midX, y: body.midY), endRadius: body.width * 0.46,
                               options: [])
        ctx.restoreGState()

        // the bars, one gradient across all of them; three bolder ones where five would blur
        let tiny = side <= 20
        let heights: [CGFloat] = tiny ? [0.55, 1.0, 0.55] : barHeights
        let barWidth = body.width * (tiny ? 0.17 : 0.088)
        let gap = body.width * (tiny ? 0.11 : 0.058)
        let total = CGFloat(heights.count) * barWidth + CGFloat(heights.count - 1) * gap
        let tallest = body.height * (tiny ? 0.64 : 0.50)
        let bars = CGMutablePath()
        for (i, h) in heights.enumerated() {
            let height = tallest * h
            let x = body.midX - total / 2 + CGFloat(i) * (barWidth + gap)
            let bar = CGRect(x: x, y: body.midY - height / 2, width: barWidth, height: height)
            bars.addPath(CGPath(roundedRect: bar, cornerWidth: barWidth / 2, cornerHeight: barWidth / 2, transform: nil))
        }
        let barGradient = CGGradient(colorsSpace: space, colors: aurora.map(\.cgColor) as CFArray,
                                     locations: [0, 0.36, 0.68, 1])!
        if !tiny {      // a glow under the bars; at 16 px it would only blur them
            ctx.saveGState()
            ctx.setShadow(offset: .zero, blur: side * 0.035, color: aurora[1].withAlphaComponent(0.55).cgColor)
            ctx.addPath(bars)
            ctx.setFillColor(NSColor.white.cgColor)
            ctx.fillPath()
            ctx.restoreGState()
        }
        ctx.saveGState()
        ctx.addPath(bars)
        ctx.clip()
        ctx.drawLinearGradient(barGradient, start: CGPoint(x: body.midX - total / 2, y: body.midY),
                               end: CGPoint(x: body.midX + total / 2, y: body.midY), options: [])
        ctx.restoreGState()
    }

    static func image(size: CGFloat) -> NSImage {
        NSImage(size: NSSize(width: size, height: size), flipped: false) { rect in
            guard let ctx = NSGraphicsContext.current?.cgContext else { return false }
            draw(in: rect, ctx)
            return true
        }
    }

    static func png(pixels: Int) -> Data? {
        guard let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels,
                                         bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                                         colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0),
              let gc = NSGraphicsContext(bitmapImageRep: rep) else { return nil }
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = gc
        draw(in: CGRect(x: 0, y: 0, width: pixels, height: pixels), gc.cgContext)
        NSGraphicsContext.restoreGraphicsState()
        return rep.representation(using: .png, properties: [:])
    }

    /// An .iconset folder for `iconutil -c icns`.
    static func writeIconset(to dir: String) -> Bool {
        do {
            try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
            for points in [16, 32, 128, 256, 512] {
                for scale in [1, 2] {
                    let name = scale == 1 ? "icon_\(points)x\(points).png" : "icon_\(points)x\(points)@2x.png"
                    guard let data = png(pixels: points * scale) else { return false }
                    try data.write(to: URL(fileURLWithPath: dir).appendingPathComponent(name))
                }
            }
            return true
        } catch {
            print("icon: \(error)")
            return false
        }
    }
}
