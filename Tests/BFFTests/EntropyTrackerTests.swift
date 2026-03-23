import Testing
@testable import BFF

@Suite("Entropy Tracker")
struct EntropyTrackerTests {

    @Test("Shannon entropy of uniform random is ~8.0")
    func uniformEntropy() {
        var tape = [UInt8](repeating: 0, count: 256)
        for i in 0..<256 { tape[i] = UInt8(i) }
        let entropy = EntropyTracker.shannonEntropy(tape)
        #expect(entropy > 7.9 && entropy <= 8.0)
    }

    @Test("Shannon entropy of constant bytes is 0.0")
    func constantEntropy() {
        let tape = [UInt8](repeating: 42, count: 64)
        let entropy = EntropyTracker.shannonEntropy(tape)
        #expect(entropy == 0.0)
    }

    @Test("Shannon entropy of two-value tape is 1.0")
    func twoValueEntropy() {
        var tape = [UInt8](repeating: 0, count: 64)
        for i in 32..<64 { tape[i] = 1 }
        let entropy = EntropyTracker.shannonEntropy(tape)
        #expect(abs(entropy - 1.0) < 0.01)
    }

    @Test("BFF instruction frequency counts correctly")
    func instructionFrequency() {
        let tape: [UInt8] = [43, 45, 43, 43, 60, 0, 0, 0]
        let freq = EntropyTracker.bffInstructionFrequency(tape)
        #expect(freq[43] == 3)
        #expect(freq[45] == 1)
        #expect(freq[60] == 1)
        #expect(freq[62] == nil || freq[62] == 0)
    }
}
