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

    @Test("Auto-tune caps interactions at 500K")
    func autoTuneInteractions() {
        let interactions = SoupConfig.autoTuneInteractions(population: 16_000_000)
        #expect(interactions == 500_000)
    }

    @Test("Auto-tune caps at population/2 for small populations")
    func autoTuneSmallPopulation() {
        let interactions = SoupConfig.autoTuneInteractions(population: 1000)
        #expect(interactions == 500)
    }
}
