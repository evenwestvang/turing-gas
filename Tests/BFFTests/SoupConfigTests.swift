import Testing
@testable import BFF

@Suite("Soup Config")
struct SoupConfigTests {

    @Test("Max population calculation")
    func maxPopulation() {
        // 1 GB available, 80% usable, 64 bytes per tape
        let pop = SoupConfig.maxPopulation(bytes: 1_000_000_000, tapeLength: 64)
        #expect(pop == 12_500_000) // 800MB / 64
    }

    @Test("Auto-tune interactions respects bandwidth budget")
    func autoTuneInteractions() {
        let budget = 9 * 1024 * 1024 * 1024 // 9 GB
        let pop = 1_700_000_000
        let interactions = SoupConfig.autoTuneInteractions(population: pop, bandwidthBudget: budget)
        #expect(interactions > 35_000_000)
        #expect(interactions < 40_000_000)
    }

    @Test("Auto-tune caps at population/2 for small populations")
    func autoTuneSmallPopulation() {
        let interactions = SoupConfig.autoTuneInteractions(population: 1000)
        #expect(interactions == 500)
    }
}
