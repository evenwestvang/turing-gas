import Testing
@testable import BFF

@Suite("Soup Config")
struct SoupConfigTests {

    @Test("Max population calculation")
    func maxPopulation() {
        // Small input: uses full amount (under 1GB cap)
        let pop = SoupConfig.maxPopulation(bytes: 500_000_000, tapeLength: 64)
        #expect(pop == 500_000_000 / 64)

        // Large input: capped at maxSoupBytes
        let popLarge = SoupConfig.maxPopulation(bytes: 100_000_000_000, tapeLength: 64)
        #expect(popLarge == SoupConfig.maxSoupBytes / 64)
    }

    @Test("Auto-tune keeps constant GPU budget across maxSteps")
    func autoTuneInteractions() {
        // With 256 steps: budget/256 = 500K interactions
        let at256 = SoupConfig.autoTuneInteractions(population: 16_000_000, maxSteps: 256)
        #expect(at256 == 500_000)

        // With 8192 steps: budget/8192 ≈ 15625 interactions
        let at8192 = SoupConfig.autoTuneInteractions(population: 16_000_000, maxSteps: 8192)
        #expect(at8192 == 15_625)

        // Total work stays roughly constant
        #expect(at256 * 256 == at8192 * 8192)
    }

    @Test("Auto-tune caps at population/2 for small populations")
    func autoTuneSmallPopulation() {
        let interactions = SoupConfig.autoTuneInteractions(population: 1000, maxSteps: 256)
        #expect(interactions == 500)
    }
}
