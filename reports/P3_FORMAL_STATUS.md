# 正式 P3 启动快照（2026-11-05）

2026-11-05 已在 lab158 GPU0 实际启动监督器，PID3173878。
启动时首轮为 lr1e-5、seed42；已确认进入原生forward/backward，载入全部1181条训练记录。
此启动快照不代表后续完成状态；截至快照，六轮训练和独立测试尚未完成，没有正式P3最终准确率。

已通过55项检查；全部1181条原生token/loss/上下文合同通过，没有样本丢失。
本地与服务器独立生成的协议哈希均为：
`7ad62ef39c47349ddb05ba188d7a11e0175d6b2366321ff13f87d2399f34015b`。
实际训练源码commit为 `8e2629a`，详见服务器 results/p3_formal_v1/training_source_commit.txt。

预注册方案见 P3_FORMAL_PROTOCOL.md。单卡串行六轮（2档学习率×3seed），各1epoch，
仅按dev框架macro Joint的三seed均值选择学习率，固定该档所有3个最终checkpoint。
之后自动评测Pro-test132、MacNet整组留出279、原版184及匹配的unmerged零样本基线。
测试标签仅在全部模型退出后离线评分，不参与学习率、checkpoint或seed选择。
Prompt、候选全集、候选顺序、8192预算及原压缩规则保持不变；原版184条请求已与P2逐条核对一致。

GPU1–7上有他人作业，不使用、不停止。异常、超时、信号均清理本实验进程组；模型子进程有父进程死亡信号。
监督器脱离SSH运行，阶段前检查空闲，检测GPU0出现他人作业即释放本实验。
原生回退实现较慢，按试训速度估计六轮单卡训练需要一天以上，整体有72小时上限。

远端状态查看：

```bash
cd /home/fangc/failure-attribution-p2-20261104
.venv-p2/bin/python scripts/p3f_run.py
```

状态每15秒更新，含当前阶段和前向microbatch数；日志与全部结果保存在 results/p3_formal_v1/。
本地跟进器只读取状态、在完成/错误后同步记录并验收，不分配GPU、不重启模型、不修改训练参数。
本地最新观测为 results/p3_formal_v1/remote_status.json；成功同步后生成 local_delivery_receipt.json。
完整模型权重保留在lab158的 runs/p3_formal_v1_lr*_s*/，回传清单包含各文件SHA256，不把未传输的权重标成已本地校验。
若跟进器因网络中断停止，服务器监督器继续按原协议运行；它自身仍有超时和清理保障。

P4/P5保持禁用。只有完整训练、独立评测和离线验收真实完成后，才会写 P3_FORMAL.md 及最终完成状态。
