import AppKit
import CoreImage
import Foundation
import ImageIO

private struct PickerFailure: Error, LocalizedError, CustomStringConvertible {
    let description: String

    var errorDescription: String? {
        description
    }

    init(_ description: String) {
        self.description = description
    }
}

private struct MaskOverlay {
    let index: Int
    let width: Int
    let height: Int
    let pixels: [UInt8]
    let image: CGImage
    let outline: CGPath
    let badgePoint: CGPoint

    func contains(x: Int, y: Int) -> Bool {
        guard x >= 0, x < width, y >= 0, y < height else { return false }
        return pixels[y * width + x] >= 128
    }
}

private struct LoadedPicker {
    let preview: NSImage
    let imageWidth: Int
    let imageHeight: Int
    let masks: [MaskOverlay]
}

private let maskColors: [NSColor] = [
    NSColor(srgbRed: 0.20, green: 0.80, blue: 0.95, alpha: 1.0),
    NSColor(srgbRed: 1.00, green: 0.57, blue: 0.23, alpha: 1.0),
    NSColor(srgbRed: 0.42, green: 0.88, blue: 0.48, alpha: 1.0),
    NSColor(srgbRed: 0.78, green: 0.52, blue: 1.00, alpha: 1.0),
    NSColor(srgbRed: 1.00, green: 0.36, blue: 0.48, alpha: 1.0),
    NSColor(srgbRed: 0.34, green: 0.60, blue: 1.00, alpha: 1.0),
    NSColor(srgbRed: 0.98, green: 0.84, blue: 0.24, alpha: 1.0),
    NSColor(srgbRed: 0.30, green: 0.88, blue: 0.78, alpha: 1.0),
    NSColor(srgbRed: 0.96, green: 0.46, blue: 0.90, alpha: 1.0),
    NSColor(srgbRed: 0.63, green: 0.91, blue: 0.30, alpha: 1.0),
]

private func color(for maskIndex: Int) -> NSColor {
    maskColors[maskIndex % maskColors.count]
}

private func writeStandardError(_ message: String) {
    if let data = (message.hasSuffix("\n") ? message : message + "\n").data(using: .utf8) {
        FileHandle.standardError.write(data)
    }
}

private func fail(_ message: String) -> Never {
    writeStandardError("MatchPicker: \(message)")
    exit(1)
}

private func loadPreview(at url: URL) throws -> CGImage {
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else {
        throw PickerFailure("cannot open preview image at \(url.path)")
    }
    guard let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
          let rawImage = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
        throw PickerFailure("cannot decode preview image at \(url.path)")
    }

    let orientation = (properties[kCGImagePropertyOrientation] as? NSNumber)?.intValue ?? 1
    guard (1...8).contains(orientation) else {
        throw PickerFailure("preview has invalid EXIF orientation \(orientation)")
    }
    guard orientation != 1 else { return rawImage }

    let oriented = CIImage(cgImage: rawImage).oriented(forExifOrientation: Int32(orientation))
    let extent = oriented.extent.integral
    let context = CIContext(options: [.cacheIntermediates: false])
    guard extent.width >= 1, extent.height >= 1,
          let image = context.createCGImage(oriented, from: extent) else {
        throw PickerFailure("cannot apply preview orientation")
    }
    return image
}

private func maskPixelCount(width: Int, height: Int) throws -> Int {
    let (count, overflow) = width.multipliedReportingOverflow(by: height)
    guard width > 0, height > 0, !overflow else {
        throw PickerFailure("invalid mask dimensions \(width)x\(height)")
    }
    return count
}

private func maskPixels(from image: CGImage) throws -> [UInt8] {
    let width = image.width
    let height = image.height
    let count = try maskPixelCount(width: width, height: height)

    if image.colorSpace?.model == .monochrome,
       image.bitsPerComponent == 8,
       image.bitsPerPixel == 8,
       let provider = image.dataProvider,
       let data = provider.data,
       let source = CFDataGetBytePtr(data) {
        let sourceRowBytes = image.bytesPerRow
        guard sourceRowBytes >= width, CFDataGetLength(data) >= sourceRowBytes * height else {
            throw PickerFailure("cannot read grayscale mask pixels")
        }
        var pixels = [UInt8](repeating: 0, count: count)
        for row in 0..<height {
            let sourceStart = row * sourceRowBytes
            let destinationStart = row * width
            for column in 0..<width {
                pixels[destinationStart + column] = source[sourceStart + column]
            }
        }
        return pixels
    }

    var pixels = [UInt8](repeating: 0, count: count)
    let colorSpace = CGColorSpaceCreateDeviceGray()
    let created = pixels.withUnsafeMutableBytes { buffer -> CGContext? in
        guard let baseAddress = buffer.baseAddress else { return nil }
        return CGContext(
            data: baseAddress,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.none.rawValue
        )
    }
    guard let context = created else {
        throw PickerFailure("cannot allocate grayscale mask buffer")
    }
    context.interpolationQuality = .none
    context.setFillColor(gray: 0, alpha: 1)
    context.fill(CGRect(x: 0, y: 0, width: width, height: height))
    context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
    return pixels
}

private func maskOutline(pixels: [UInt8], width: Int, height: Int) -> CGPath {
    let path = CGMutablePath()

    func foreground(_ x: Int, _ y: Int) -> Bool {
        guard x >= 0, x < width, y >= 0, y < height else { return false }
        return pixels[y * width + x] >= 128
    }

    for row in 0..<height {
        var topStart: Int?
        var bottomStart: Int?
        for column in 0...width {
            let topEdge = column < width && foreground(column, row) && !foreground(column, row - 1)
            if topEdge {
                if topStart == nil { topStart = column }
            } else if let start = topStart {
                path.move(to: CGPoint(x: start, y: row))
                path.addLine(to: CGPoint(x: column, y: row))
                topStart = nil
            }

            let bottomEdge = column < width && foreground(column, row) && !foreground(column, row + 1)
            if bottomEdge {
                if bottomStart == nil { bottomStart = column }
            } else if let start = bottomStart {
                path.move(to: CGPoint(x: start, y: row + 1))
                path.addLine(to: CGPoint(x: column, y: row + 1))
                bottomStart = nil
            }
        }
    }

    for column in 0..<width {
        var leftStart: Int?
        var rightStart: Int?
        for row in 0...height {
            let leftEdge = row < height && foreground(column, row) && !foreground(column - 1, row)
            if leftEdge {
                if leftStart == nil { leftStart = row }
            } else if let start = leftStart {
                path.move(to: CGPoint(x: column, y: start))
                path.addLine(to: CGPoint(x: column, y: row))
                leftStart = nil
            }

            let rightEdge = row < height && foreground(column, row) && !foreground(column + 1, row)
            if rightEdge {
                if rightStart == nil { rightStart = row }
            } else if let start = rightStart {
                path.move(to: CGPoint(x: column + 1, y: start))
                path.addLine(to: CGPoint(x: column + 1, y: row))
                rightStart = nil
            }
        }
    }

    return path
}

private func badgePoint(pixels: [UInt8], width: Int, height: Int) -> CGPoint {
    var firstForeground: CGPoint?
    var sumX = 0.0
    var sumY = 0.0
    var sampleCount = 0

    for y in 0..<height {
        let rowOffset = y * width
        for x in 0..<width where pixels[rowOffset + x] >= 128 {
            if firstForeground == nil {
                firstForeground = CGPoint(x: CGFloat(x) + 0.5, y: CGFloat(y) + 0.5)
            }
            sumX += Double(x) + 0.5
            sumY += Double(y) + 0.5
            sampleCount += 1
        }
    }

    guard let fallback = firstForeground, sampleCount > 0 else {
        return CGPoint(x: CGFloat(width) / 2, y: CGFloat(height) / 2)
    }
    let centerX = Int((sumX / Double(sampleCount)).rounded())
    let centerY = Int((sumY / Double(sampleCount)).rounded())
    if centerX >= 0, centerX < width, centerY >= 0, centerY < height,
       pixels[centerY * width + centerX] >= 128 {
        return CGPoint(x: CGFloat(centerX) + 0.5, y: CGFloat(centerY) + 0.5)
    }

    let radius = min(64, max(width, height))
    var closest: CGPoint?
    var closestDistance = Int.max
    for y in max(0, centerY - radius)...min(height - 1, centerY + radius) {
        for x in max(0, centerX - radius)...min(width - 1, centerX + radius)
        where pixels[y * width + x] >= 128 {
            let dx = x - centerX
            let dy = y - centerY
            let distance = dx * dx + dy * dy
            if distance < closestDistance {
                closestDistance = distance
                closest = CGPoint(x: CGFloat(x) + 0.5, y: CGFloat(y) + 0.5)
            }
        }
    }
    return closest ?? fallback
}

private func makeMaskImage(pixels: [UInt8], width: Int, height: Int) throws -> CGImage {
    let colorSpace = CGColorSpaceCreateDeviceGray()
    guard let provider = CGDataProvider(data: Data(pixels) as CFData) else {
        throw PickerFailure("cannot create a mask image provider")
    }
    guard let image = CGImage(
        width: width,
        height: height,
        bitsPerComponent: 8,
        bitsPerPixel: 8,
        bytesPerRow: width,
        space: colorSpace,
        bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
        provider: provider,
        decode: nil,
        shouldInterpolate: false,
        intent: .defaultIntent
    ) else {
        throw PickerFailure("cannot create normalized mask image")
    }
    return image
}

private func loadMask(at url: URL, index: Int, width: Int, height: Int) throws -> MaskOverlay {
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
          let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
        throw PickerFailure("cannot decode mask \(index) at \(url.path)")
    }
    guard image.width == width, image.height == height else {
        throw PickerFailure(
            "mask \(index) is \(image.width)x\(image.height), expected \(width)x\(height) to match preview"
        )
    }

    let pixels = try maskPixels(from: image)
    let normalizedImage = try makeMaskImage(pixels: pixels, width: width, height: height)
    return MaskOverlay(
        index: index,
        width: width,
        height: height,
        pixels: pixels,
        image: normalizedImage,
        outline: maskOutline(pixels: pixels, width: width, height: height),
        badgePoint: badgePoint(pixels: pixels, width: width, height: height)
    )
}

private func loadPicker(directory: URL) throws -> LoadedPicker {
    var isDirectory: ObjCBool = false
    guard FileManager.default.fileExists(atPath: directory.path, isDirectory: &isDirectory),
          isDirectory.boolValue else {
        throw PickerFailure("not a directory: \(directory.path)")
    }

    let previewURL = directory.appendingPathComponent("preview.jpg")
    let previewImage = try loadPreview(at: previewURL)
    let imageWidth = previewImage.width
    let imageHeight = previewImage.height
    _ = try maskPixelCount(width: imageWidth, height: imageHeight)

    let contents = try FileManager.default.contentsOfDirectory(
        at: directory,
        includingPropertiesForKeys: [.isRegularFileKey],
        options: [.skipsHiddenFiles]
    )
    var maskURLs: [Int: URL] = [:]
    for url in contents where url.pathExtension == "png" {
        let stem = url.deletingPathExtension().lastPathComponent
        guard !stem.isEmpty, stem.allSatisfy({ $0.isASCII && $0.isNumber }),
              let index = Int(stem), index >= 0 else {
            continue
        }
        guard maskURLs[index] == nil else {
            throw PickerFailure("duplicate mask index \(index)")
        }
        maskURLs[index] = url
    }

    guard let maximumIndex = maskURLs.keys.max() else {
        throw PickerFailure("no candidate masks named 0.png, 1.png, ... in \(directory.path)")
    }
    for index in 0...maximumIndex where maskURLs[index] == nil {
        throw PickerFailure("candidate masks must be contiguous; missing \(index).png")
    }

    var masks: [MaskOverlay] = []
    masks.reserveCapacity(maximumIndex + 1)
    for index in 0...maximumIndex {
        guard let url = maskURLs[index] else {
            throw PickerFailure("missing mask \(index).png")
        }
        masks.append(try loadMask(at: url, index: index, width: imageWidth, height: imageHeight))
    }

    let preview = NSImage(
        cgImage: previewImage,
        size: NSSize(width: imageWidth, height: imageHeight)
    )
    return LoadedPicker(preview: preview, imageWidth: imageWidth, imageHeight: imageHeight, masks: masks)
}

private final class PhotoCanvasView: NSView {
    let imageWidth: Int
    let imageHeight: Int
    let masks: [MaskOverlay]
    let preview: NSImage
    var selectedIndices: Set<Int> = []
    var hoveredIndex: Int? {
        didSet {
            if oldValue != hoveredIndex { needsDisplay = true }
        }
    }
    var onToggle: ((Int) -> Void)?

    private var imageTrackingArea: NSTrackingArea?

    init(loaded: LoadedPicker) {
        imageWidth = loaded.imageWidth
        imageHeight = loaded.imageHeight
        masks = loaded.masks
        preview = loaded.preview
        super.init(frame: .zero)
        wantsLayer = true
        layer?.backgroundColor = NSColor(srgbRed: 0.055, green: 0.06, blue: 0.075, alpha: 1).cgColor
        setAccessibilityElement(true)
        setAccessibilityRole(.image)
        setAccessibilityLabel("Matches")
        setAccessibilityHelp("Click a match to toggle it. Right-click overlapping matches to choose one.")
        setAccessibilityCustomActions(masks.map { mask in
            NSAccessibilityCustomAction(name: "Toggle match \(mask.index + 1)") { [weak self] in
                self?.onToggle?(mask.index)
                return true
            }
        })
    }

    required init?(coder: NSCoder) {
        nil
    }

    override var isFlipped: Bool {
        true
    }

    override func updateTrackingAreas() {
        if let imageTrackingArea {
            removeTrackingArea(imageTrackingArea)
        }
        let trackingArea = NSTrackingArea(
            rect: .zero,
            options: [.mouseMoved, .mouseEnteredAndExited, .activeInKeyWindow, .inVisibleRect],
            owner: self,
            userInfo: nil
        )
        addTrackingArea(trackingArea)
        imageTrackingArea = trackingArea
        super.updateTrackingAreas()
    }

    private var fittedImageRect: CGRect {
        let inset = bounds.insetBy(dx: 16, dy: 16)
        guard inset.width > 0, inset.height > 0 else { return .zero }
        let scale = min(inset.width / CGFloat(imageWidth), inset.height / CGFloat(imageHeight))
        let size = CGSize(width: CGFloat(imageWidth) * scale, height: CGFloat(imageHeight) * scale)
        return CGRect(
            x: inset.midX - size.width / 2,
            y: inset.midY - size.height / 2,
            width: size.width,
            height: size.height
        ).integral
    }

    private func matches(at point: NSPoint) -> [Int] {
        let displayRect = fittedImageRect
        guard displayRect.width > 0, displayRect.contains(point) else { return [] }
        let x = min(imageWidth - 1, max(0, Int((point.x - displayRect.minX) / displayRect.width * CGFloat(imageWidth))))
        let y = min(imageHeight - 1, max(0, Int((point.y - displayRect.minY) / displayRect.height * CGFloat(imageHeight))))
        return masks.reversed().compactMap { $0.contains(x: x, y: y) ? $0.index : nil }
    }

    override func menu(for event: NSEvent) -> NSMenu? {
        let hits = matches(at: convert(event.locationInWindow, from: nil))
        guard hits.count > 1 else { return nil }
        let menu = NSMenu()
        for index in hits {
            let item = menu.addItem(withTitle: "Match \(index + 1)", action: #selector(toggleOverlappingMatch(_:)), keyEquivalent: "")
            item.target = self
            item.tag = index
            item.state = selectedIndices.contains(index) ? .on : .off
        }
        return menu
    }

    @objc private func toggleOverlappingMatch(_ sender: NSMenuItem) {
        onToggle?(sender.tag)
    }

    private func updateHover(at point: NSPoint) {
        let next = matches(at: point).first
        hoveredIndex = next
        toolTip = next.map { "Match \($0 + 1)" }
    }

    override func mouseMoved(with event: NSEvent) {
        updateHover(at: convert(event.locationInWindow, from: nil))
        super.mouseMoved(with: event)
    }

    override func mouseEntered(with event: NSEvent) {
        updateHover(at: convert(event.locationInWindow, from: nil))
        super.mouseEntered(with: event)
    }

    override func mouseExited(with event: NSEvent) {
        hoveredIndex = nil
        toolTip = nil
        super.mouseExited(with: event)
    }

    override func mouseUp(with event: NSEvent) {
        let point = convert(event.locationInWindow, from: nil)
        if let index = matches(at: point).first {
            onToggle?(index)
            updateHover(at: point)
        }
        super.mouseUp(with: event)
    }

    override func draw(_ dirtyRect: NSRect) {
        NSColor(srgbRed: 0.055, green: 0.06, blue: 0.075, alpha: 1).setFill()
        dirtyRect.fill()

        let displayRect = fittedImageRect
        guard displayRect.width > 0, displayRect.height > 0,
              let context = NSGraphicsContext.current?.cgContext else { return }

        NSGraphicsContext.saveGraphicsState()
        NSBezierPath(rect: displayRect).addClip()
        NSGraphicsContext.current?.imageInterpolation = .high
        preview.draw(
            in: displayRect,
            from: NSRect(origin: .zero, size: preview.size),
            operation: .sourceOver,
            fraction: 1,
            respectFlipped: true,
            hints: nil
        )

        if hoveredIndex != nil, let hovered = hoveredIndex,
           let mask = masks.first(where: { $0.index == hovered }) {
            drawFill(
                mask,
                in: displayRect,
                color: color(for: hovered),
                alpha: selectedIndices.contains(hovered) ? 0.40 : 0.20,
                context: context
            )
        }

        for mask in masks where selectedIndices.contains(mask.index) {
            drawFill(
                mask,
                in: displayRect,
                color: color(for: mask.index),
                alpha: mask.index == hoveredIndex ? 0.42 : 0.28,
                context: context
            )
        }

        for mask in masks {
            let isSelected = selectedIndices.contains(mask.index)
            strokeOutline(
                mask,
                in: displayRect,
                lineWidth: isSelected ? 3.4 : 2.4,
                color: NSColor.black.withAlphaComponent(isSelected ? 0.65 : 0.48),
                context: context
            )
        }
        for mask in masks {
            let isSelected = selectedIndices.contains(mask.index)
            strokeOutline(
                mask,
                in: displayRect,
                lineWidth: isSelected ? 1.8 : 1.15,
                color: color(for: mask.index).withAlphaComponent(isSelected ? 1 : 0.82),
                context: context
            )
        }

        if let hoveredIndex, let mask = masks.first(where: { $0.index == hoveredIndex }) {
            strokeOutline(
                mask,
                in: displayRect,
                lineWidth: 4.8,
                color: NSColor.black.withAlphaComponent(0.70),
                context: context
            )
            strokeOutline(
                mask,
                in: displayRect,
                lineWidth: 2.8,
                color: NSColor(srgbRed: 1, green: 0.93, blue: 0.35, alpha: 1),
                context: context
            )
        }
        NSGraphicsContext.restoreGraphicsState()

        drawBorder(around: displayRect)
        for mask in masks where selectedIndices.contains(mask.index) || mask.index == hoveredIndex {
            drawBadge(for: mask, in: displayRect)
        }
    }

    private func drawFill(
        _ mask: MaskOverlay,
        in rect: CGRect,
        color: NSColor,
        alpha: CGFloat,
        context: CGContext
    ) {
        context.saveGState()
        context.translateBy(x: rect.minX, y: rect.maxY)
        context.scaleBy(x: 1, y: -1)
        let localRect = CGRect(origin: .zero, size: rect.size)
        context.clip(to: localRect, mask: mask.image)
        context.setFillColor(color.withAlphaComponent(alpha).cgColor)
        context.fill(localRect)
        context.restoreGState()
    }

    private func strokeOutline(
        _ mask: MaskOverlay,
        in rect: CGRect,
        lineWidth: CGFloat,
        color: NSColor,
        context: CGContext
    ) {
        let scale = rect.width / CGFloat(imageWidth)
        guard scale > 0 else { return }
        context.saveGState()
        context.translateBy(x: rect.minX, y: rect.minY)
        context.scaleBy(x: scale, y: scale)
        context.addPath(mask.outline)
        context.setLineWidth(lineWidth / scale)
        context.setLineCap(.round)
        context.setLineJoin(.round)
        context.setStrokeColor(color.cgColor)
        context.strokePath()
        context.restoreGState()
    }

    private func drawBorder(around rect: CGRect) {
        NSColor.white.withAlphaComponent(0.20).setStroke()
        let border = NSBezierPath(rect: rect.insetBy(dx: 0.5, dy: 0.5))
        border.lineWidth = 1
        border.stroke()
    }

    private func drawBadge(for mask: MaskOverlay, in rect: CGRect) {
        let scale = rect.width / CGFloat(imageWidth)
        let label = "\(mask.index + 1)" as NSString
        let attributes: [NSAttributedString.Key: Any] = [
            .font: NSFont.monospacedDigitSystemFont(ofSize: 10, weight: .bold),
            .foregroundColor: NSColor.white,
        ]
        let textSize = label.size(withAttributes: attributes)
        let width = max(20, textSize.width + 9)
        let badgeRect = CGRect(
            x: rect.minX + mask.badgePoint.x * scale - width / 2,
            y: rect.minY + mask.badgePoint.y * scale - 10,
            width: width,
            height: 20
        ).offsetBy(dx: 0, dy: 0)
        let clamped = CGRect(
            x: min(max(rect.minX + 2, badgeRect.minX), rect.maxX - badgeRect.width - 2),
            y: min(max(rect.minY + 2, badgeRect.minY), rect.maxY - badgeRect.height - 2),
            width: badgeRect.width,
            height: badgeRect.height
        )
        let path = NSBezierPath(roundedRect: clamped, xRadius: 6, yRadius: 6)
        NSColor.black.withAlphaComponent(0.82).setFill()
        path.fill()
        color(for: mask.index).setStroke()
        path.lineWidth = 1.5
        path.stroke()
        let textPoint = CGPoint(
            x: clamped.midX - textSize.width / 2,
            y: clamped.midY - textSize.height / 2
        )
        label.draw(at: textPoint, withAttributes: attributes)
    }
}

private final class PickerAppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate {
    private let loaded: LoadedPicker
    private var window: NSWindow?
    private var canvas: PhotoCanvasView?
    private var applyButton: NSButton?
    private var selectedIndices: Set<Int> = []
    private var localEventMonitor: Any?
    private var activationObserver: NSObjectProtocol?
    private var parentProcessSource: DispatchSourceProcess?
    private var parentCheckTimer: DispatchSourceTimer?
    private var finished = false

    init(loaded: LoadedPicker) {
        self.loaded = loaded
        super.init()
    }

    func applicationWillFinishLaunching(_ notification: Notification) {
        installMainMenu()
        startParentProcessMonitor()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        guard !finished else { return }
        buildWindow()
        showWindowInFront()
        installEventMonitor()
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        finish(output: nil, status: 2)
    }

    func applicationWillTerminate(_ notification: Notification) {
        finish(output: nil, status: 2)
    }

    func windowWillClose(_ notification: Notification) {
        finish(output: nil, status: 2)
    }

    private func installMainMenu() {
        let mainMenu = NSMenu()
        let appMenuItem = NSMenuItem()
        mainMenu.addItem(appMenuItem)
        let appMenu = NSMenu()
        appMenuItem.submenu = appMenu

        let cancelItem = NSMenuItem(
            title: "Cancel",
            action: #selector(cancelButtonPressed(_:)),
            keyEquivalent: "\u{1b}"
        )
        cancelItem.target = self
        appMenu.addItem(cancelItem)
        appMenu.addItem(.separator())
        let quitItem = NSMenuItem(
            title: "Quit MatchPicker",
            action: #selector(NSApplication.terminate(_:)),
            keyEquivalent: "q"
        )
        appMenu.addItem(quitItem)
        NSApp.mainMenu = mainMenu
    }

    private func buildWindow() {
        let screenFrame = NSScreen.main?.visibleFrame ?? CGRect(x: 0, y: 0, width: 1280, height: 800)
        let width = min(1120, max(760, screenFrame.width * 0.80))
        let height = min(800, max(540, screenFrame.height * 0.84))
        let frame = CGRect(
            x: screenFrame.midX - width / 2,
            y: screenFrame.midY - height / 2,
            width: width,
            height: height
        )
        let pickerWindow = NSWindow(
            contentRect: frame,
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        pickerWindow.title = "Pick Matches"
        pickerWindow.minSize = NSSize(width: 500, height: 340)
        pickerWindow.isReleasedWhenClosed = false
        pickerWindow.delegate = self
        pickerWindow.tabbingMode = .disallowed
        pickerWindow.collectionBehavior.insert(.moveToActiveSpace)
        pickerWindow.acceptsMouseMovedEvents = true
        pickerWindow.level = .floating
        window = pickerWindow

        let root = NSView()
        root.translatesAutoresizingMaskIntoConstraints = false
        pickerWindow.contentView = root

        let canvasView = PhotoCanvasView(loaded: loaded)
        canvasView.translatesAutoresizingMaskIntoConstraints = false
        canvasView.onToggle = { [weak self] index in
            self?.toggleSelection(at: index)
        }
        canvas = canvasView

        let cancel = NSButton(title: "Cancel", target: self, action: #selector(cancelButtonPressed(_:)))
        cancel.bezelStyle = .rounded
        cancel.keyEquivalent = "\u{1b}"
        cancel.toolTip = "Close without selecting (Escape)"

        let useAll = NSButton(title: "Use All", target: self, action: #selector(useAllButtonPressed(_:)))
        useAll.bezelStyle = .rounded
        useAll.toolTip = "Use every match"

        let apply = NSButton(title: "Apply", target: self, action: #selector(applyButtonPressed(_:)))
        apply.bezelStyle = .rounded
        apply.keyEquivalent = "\r"
        apply.isEnabled = false
        apply.toolTip = "Apply the selected matches (Return)"
        applyButton = apply

        let invert = NSButton(title: "Invert Selection", target: self, action: #selector(invertSelection(_:)))
        invert.bezelStyle = .rounded
        invert.toolTip = "Select unselected matches and deselect selected matches"

        let buttons = NSStackView(views: [useAll, invert, cancel, apply])
        buttons.orientation = .horizontal
        buttons.spacing = 8
        buttons.translatesAutoresizingMaskIntoConstraints = false
        root.addSubview(canvasView)
        root.addSubview(buttons)
        NSLayoutConstraint.activate([
            canvasView.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            canvasView.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            canvasView.topAnchor.constraint(equalTo: root.topAnchor),
            canvasView.bottomAnchor.constraint(equalTo: buttons.topAnchor, constant: -10),
            buttons.centerXAnchor.constraint(equalTo: root.centerXAnchor),
            buttons.bottomAnchor.constraint(equalTo: root.bottomAnchor, constant: -10),
        ])
        updateSelectionStatus()
    }

    private func showWindowInFront() {
        guard let window else { return }
        window.makeKeyAndOrderFront(nil)
        window.orderFrontRegardless()
        NSApp.activate(ignoringOtherApps: true)

        activationObserver = NotificationCenter.default.addObserver(
            forName: NSApplication.didBecomeActiveNotification,
            object: NSApp,
            queue: .main
        ) { [weak self] _ in
            self?.window?.level = .normal
        }
        if NSApp.isActive {
            window.level = .normal
        }

        DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) { [weak self] in
            guard let self, !self.finished else { return }
            self.window?.makeKeyAndOrderFront(nil)
            self.window?.orderFrontRegardless()
        }
    }

    private func installEventMonitor() {
        localEventMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            guard let self else { return event }
            switch event.keyCode {
            case 53:
                self.cancel()
                return nil
            case 36, 76:
                if self.selectedIndices.isEmpty {
                    NSSound.beep()
                } else {
                    self.applySelection()
                }
                return nil
            default:
                return event
            }
        }
    }

    private func startParentProcessMonitor() {
        let parent = getppid()
        guard parent > 1 else {
            finish(output: nil, status: 2)
        }
        let source = DispatchSource.makeProcessSource(identifier: parent, eventMask: .exit, queue: .main)
        source.setEventHandler { [weak self] in
            self?.finish(output: nil, status: 2)
        }
        parentProcessSource = source
        source.resume()
        let checkTimer = DispatchSource.makeTimerSource(queue: .main)
        checkTimer.schedule(deadline: .now() + 0.5, repeating: 0.5)
        checkTimer.setEventHandler { [weak self] in
            guard let self, !self.finished else { return }
            if getppid() != parent {
                self.finish(output: nil, status: 2)
            }
        }
        parentCheckTimer = checkTimer
        checkTimer.resume()
        if getppid() <= 1 || (kill(parent, 0) != 0 && errno == ESRCH) {
            finish(output: nil, status: 2)
        }
    }

    private func toggleSelection(at index: Int) {
        if !selectedIndices.insert(index).inserted {
            selectedIndices.remove(index)
        }
        updateSelectionStatus()
    }

    @objc private func invertSelection(_ sender: Any?) {
        selectedIndices = Set(loaded.masks.indices).subtracting(selectedIndices)
        updateSelectionStatus()
    }

    private func updateSelectionStatus() {
        canvas?.selectedIndices = selectedIndices
        canvas?.needsDisplay = true
        applyButton?.isEnabled = !selectedIndices.isEmpty
    }

    @objc private func applyButtonPressed(_ sender: Any?) {
        applySelection()
    }

    private func applySelection() {
        guard !selectedIndices.isEmpty else {
            NSSound.beep()
            return
        }
        let output = selectedIndices.sorted().map(String.init).joined(separator: ",")
        finish(output: output, status: 0)
    }

    @objc private func useAllButtonPressed(_ sender: Any?) {
        finish(output: "all", status: 0)
    }

    @objc private func cancelButtonPressed(_ sender: Any?) {
        cancel()
    }

    private func cancel() {
        finish(output: nil, status: 2)
    }

    private func finish(output: String?, status: Int32) -> Never {
        guard !finished else { exit(status) }
        finished = true
        if let output, let data = (output + "\n").data(using: .utf8) {
            FileHandle.standardOutput.write(data)
        }
        exit(status)
    }
}

guard CommandLine.arguments.count == 2 else {
    fail("usage: MatchPicker <directory>")
}

let pickerDirectory = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true).standardizedFileURL
private let loadedPicker: LoadedPicker
do {
    loadedPicker = try loadPicker(directory: pickerDirectory)
} catch {
    fail(error.localizedDescription)
}

let application = NSApplication.shared
_ = application.setActivationPolicy(.regular)
private let appDelegate = PickerAppDelegate(loaded: loadedPicker)
application.delegate = appDelegate
application.run()
