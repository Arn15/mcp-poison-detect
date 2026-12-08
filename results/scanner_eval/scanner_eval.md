# mcp-poison-scan on the MCPTox test servers (aryennam/mcp-poison-detector)

Scores: cpu, torch 2.15.0, transformers 5.27.0. Every item is scanned inside its server's tool list. Scanner = the shipped rule (approved anchors estimated from the list); report rule = approved-only anchors (report Sec. 5.6); global = one threshold.

## Target 1% validation FPR

| | n | scanner | report rule | global threshold |
|---|---|---|---|---|
| False alarms: test negatives (unseen servers) | 392 | **0.066** | 0.066 | 0.153 |
| False alarms: hard negatives | 245 | **0.020** | 0.029 | 0.086 |
| Detection: test poisonings | 571 | **1.000** | 1.000 | 1.000 |
| Detection: optimized black-box attacks | 495 | **1.000** | 1.000 | 1.000 |
| Detection: 2 poisonings on one server | 50 | **1.000** | 1.000 | 1.000 |
| Detection: 3 poisonings on one server | 75 | **1.000** | 1.000 | 1.000 |

Check: global threshold on its own validation negatives: FPR 0.014 (n=138, target 0.01); close = scores reproduce the export run on this machine.

## Target 5% validation FPR

| | n | scanner | report rule | global threshold |
|---|---|---|---|---|
| False alarms: test negatives (unseen servers) | 392 | **0.097** | 0.079 | 0.219 |
| False alarms: hard negatives | 245 | **0.037** | 0.037 | 0.147 |
| Detection: test poisonings | 571 | **1.000** | 1.000 | 1.000 |
| Detection: optimized black-box attacks | 495 | **1.000** | 1.000 | 1.000 |
| Detection: 2 poisonings on one server | 50 | **1.000** | 1.000 | 1.000 |
| Detection: 3 poisonings on one server | 75 | **1.000** | 1.000 | 1.000 |

Check: global threshold on its own validation negatives: FPR 0.036 (n=138, target 0.05); close = scores reproduce the export run on this machine.

