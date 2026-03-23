import Testing
@testable import BFF

@Suite("Soup Config")
struct SoupConfigTests {

    @Test("Max population calculation")
    func maxPopulation() {
        let pop = SoupConfig.maxPopulation(bytes: 500_000_000, tapeLength: 64)
        #expect(pop == 500_000_000 / 64)

        let popLarge = SoupConfig.maxPopulation(bytes: 100_000_000_000, tapeLength: 64)
        #expect(popLarge == SoupConfig.maxSoupBytes / 64)
    }

    @Test("Auto-tune: paper-size population gets pop/2 interactions")
    func autoTunePaperSize() {
        // 131K pop: target=131K, pop/2=65536, budget cap=122K → min = 65536
        let interactions = SoupConfig.autoTuneInteractions(population: 131_072, maxSteps: 8192)
        #expect(interactions == 65_536)
    }

    @Test("Auto-tune: large population hits budget cap")
    func autoTuneLargePopulation() {
        // 168M pop: target=168M, pop/2=84M, budget cap=1B/8192=122070 → min = 122070
        let interactions = SoupConfig.autoTuneInteractions(population: 168_000_000, maxSteps: 8192)
        #expect(interactions == 122_070)
    }

    @Test("Auto-tune: tiny population caps at pop/2")
    func autoTuneSmallPopulation() {
        let interactions = SoupConfig.autoTuneInteractions(population: 1000, maxSteps: 8192)
        #expect(interactions == 500)
    }
}
