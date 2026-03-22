import Foundation

enum BFFInterpreter {
    static func execute(workspace: inout [UInt8], tapeLength: Int, maxSteps: Int) {
        let totalLen = workspace.count
        var ip = 0
        var head0 = 0
        var head1 = tapeLength

        for _ in 0..<maxSteps {
            let cmd = workspace[ip]
            switch cmd {
            case 43: // +
                workspace[head0] &+= 1
            case 45: // -
                workspace[head0] &-= 1
            case 60: // <
                head0 = head0 == 0 ? totalLen - 1 : head0 - 1
            case 62: // >
                head0 = (head0 + 1) % totalLen
            case 123: // {
                head1 = head1 == 0 ? totalLen - 1 : head1 - 1
            case 125: // }
                head1 = (head1 + 1) % totalLen
            case 46: // .
                workspace[head1] = workspace[head0]
            case 44: // ,
                workspace[head0] = workspace[head1]
            case 91: // [
                if workspace[head0] == 0 {
                    let savedIP = ip
                    var depth = 1
                    while depth > 0 && ip < totalLen - 1 {
                        ip += 1
                        if workspace[ip] == 91 { depth += 1 }
                        if workspace[ip] == 93 { depth -= 1 }
                    }
                    if depth > 0 { ip = savedIP }
                }
            case 93: // ]
                if workspace[head0] != 0 {
                    let savedIP = ip
                    var depth = 1
                    while depth > 0 && ip > 0 {
                        ip -= 1
                        if workspace[ip] == 93 { depth += 1 }
                        if workspace[ip] == 91 { depth -= 1 }
                    }
                    if depth > 0 { ip = savedIP }
                }
            default:
                break
            }
            ip = (ip + 1) % totalLen
        }
    }
}
