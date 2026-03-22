import SwiftUI
import BFF

@main
struct BFFApp: App {
    var body: some Scene {
        WindowGroup {
            Text("BFF Soup — initializing...")
                .frame(minWidth: 1024, minHeight: 768)
                .background(Color(red: 0.04, green: 0.04, blue: 0.04))
                .foregroundStyle(.white)
        }
        .windowStyle(.titleBar)
    }
}
