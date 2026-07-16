 从实验结果能不能找一些 bad case

 1. 7B exp, adaptive doc size, got better final acc, put some figures from wandb
2. larger model training eg Qwen3-14B
3. prof Chen need some better example to have a talk，体现在我跟你说的 bad pattern 上

1. lr tune 不好就算了，试一下adaptive doc size，然后放一些图 eg grad norm，entropy
2. 跑一个大点的 model，qwen3-14b-base 就差不多
3. 就找一些 bad pattern，你可以看我最新的那篇 paper https://arxiv.org/pdf/2607.04728
4. 最好有 token-level 或者 turn-level 的analysis