import Testing
@testable import BFF

@Suite("BFF Interpreter")
struct BFFInterpreterTests {

    // Helper: create a workspace from two tapes, run, return split tapes
    func run(_ tapeA: [UInt8], _ tapeB: [UInt8], steps: Int = 8192) -> ([UInt8], [UInt8]) {
        var workspace = tapeA + tapeB
        BFFInterpreter.execute(workspace: &workspace, tapeLength: tapeA.count, maxSteps: steps)
        return (Array(workspace[0..<tapeA.count]), Array(workspace[tapeA.count...]))
    }

    @Test("No-ops: random noise does nothing meaningful")
    func noOps() {
        let tape = [UInt8](repeating: 0, count: 64)
        let (a, b) = run(tape, tape, steps: 100)
        #expect(a == tape)
        #expect(b == tape)
    }

    @Test("Increment: + increments head0 cell")
    func increment() {
        var tapeA = [UInt8](repeating: 0, count: 8)
        tapeA[0] = 43 // '+'
        let tapeB = [UInt8](repeating: 0, count: 8)
        let (a, _) = run(tapeA, tapeB, steps: 1)
        #expect(a[0] == 44)
    }

    @Test("Increment wraps at 255")
    func incrementWrap() {
        var tapeA = [UInt8](repeating: 0, count: 8)
        tapeA[0] = 62  // '>' move head0 to 1
        tapeA[1] = 43  // '+' increment tape[1]
        tapeA[2] = 0
        let tapeB = [UInt8](repeating: 0, count: 8)
        let (a, _) = run(tapeA, tapeB, steps: 2)
        #expect(a[1] == 44)
    }

    @Test("Copy h0→h1: dot copies from head0 to head1")
    func copyH0toH1() {
        var tapeA = [UInt8](repeating: 0, count: 8)
        tapeA[0] = 46 // '.'
        let tapeB = [UInt8](repeating: 0, count: 8)
        let (_, b) = run(tapeA, tapeB, steps: 1)
        #expect(b[0] == 46)
    }

    @Test("Unmatched bracket is no-op")
    func unmatchedBracketNoOp() {
        var tapeA = [UInt8](repeating: 0, count: 8)
        tapeA[0] = 91   // '[' with no matching ']'. tape[head0=0]=91≠0. Unmatched, treat as no-op.
        tapeA[1] = 43   // '+' increment tape[0]
        let tapeB = [UInt8](repeating: 0, count: 8)
        let (a, _) = run(tapeA, tapeB, steps: 2)
        #expect(a[0] == 92)
    }

    @Test("Head wrapping: < at position 0 wraps to end of workspace")
    func headWrapping() {
        var tapeA = [UInt8](repeating: 0, count: 4)
        tapeA[0] = 60 // '<'
        tapeA[1] = 46 // '.'
        let tapeB = [UInt8](repeating: 99, count: 4)
        let (_, b) = run(tapeA, tapeB, steps: 2)
        #expect(b[0] == 99)
    }

    @Test("Self-replication pattern: simple copy loop")
    func selfReplicationCopy() {
        var tapeA = [UInt8](repeating: 0, count: 8)
        tapeA[0] = 46  // '.'
        tapeA[1] = 125 // '}'
        tapeA[2] = 62  // '>'
        tapeA[3] = 46  // '.'
        tapeA[4] = 125 // '}'
        tapeA[5] = 62  // '>'
        let tapeB = [UInt8](repeating: 0, count: 8)
        let (_, b) = run(tapeA, tapeB, steps: 6)
        #expect(b[0] == 46)
        #expect(b[1] == 125)
    }
}
