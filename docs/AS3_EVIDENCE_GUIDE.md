# AS3 归档补件与复核指南

在原运行仓库根目录执行。**不需要 GPU。** 仅用本地已有文件和 Git 对象。不要联网、拉取或合并代码，不加载模型、不启动检索、不重跑实验或汇总、不改写原件、不提交或推送。缺少材料时按项说明，继续核查其余独立项目。

| 优先级 | 交付内容 |
|---|---|
| 必需 | 第 1 节两份原始 JSON，第 2 节固定提交间完整补丁、合并原因和运行时工作区证据。无法追溯的项目须明确说明。 |
| 按需 | 第 3 节用于核实 P2 答案匹配，第 4 节用于复现旧配方配对区间。 |
| 另行许可 | 第 5 节仅在明确要求独立复算裁判结果且已获数据提供许可时办理，默认跳过。 |

本次公开仓只放指南。以下产物仅经获准的内部渠道交付。禁止上传公开仓、公开工单或公共粘贴站。终端输出也须先审查，尤其是补丁、脚本、报错和路径。

## 1. 必需 · 两份同名原文件

保留以下相对路径，优先发送未经编辑的原始文件。不要用编辑器另存、重排 JSON、转换换行或从另一目录复制同名文件替代。其余六份已验收文件无需重发。

| 来源 | 仓库相对路径 | 原字节数 | 原 SHA-256 |
|---|---|---:|---|
| A 首次汇总 | `outputs/paper/as3/as3.json` | 756464 | `34891b1ac6689233ba62e476bd805dc15a15b4bee32070016d2d4af7cf9cb957` |
| A+B 合并汇总 | `outputs/paper/as3_ab/as3.json` | 832777 | `f48d2205194750c2429084b530b1b30ebe98fe694beb3a2df9a5a4f98db93d6e` |

下面的检查只读两个指定文件，不打印 JSON 内容。输出包括实际字节数、实际 SHA-256 和校验结果。任一项失败时退出码非零。

```bash
python3 -I - <<'PY'
from pathlib import Path
import hashlib
import sys

expected = {
    "outputs/paper/as3/as3.json": (756464, "34891b1ac6689233ba62e476bd805dc15a15b4bee32070016d2d4af7cf9cb957"),
    "outputs/paper/as3_ab/as3.json": (832777, "f48d2205194750c2429084b530b1b30ebe98fe694beb3a2df9a5a4f98db93d6e"),
}
failed = False
for name, (size, target) in expected.items():
    path = Path(name)
    try:
        if any(p.is_symlink() for p in (path, *path.parents)) or not path.is_file():
            print(name, "未找到普通文件或路径含符号链接")
            failed = True
            continue
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            length = 0
            for block in iter(lambda: stream.read(65536), b""):
                digest.update(block)
                length += len(block)
        actual = digest.hexdigest()
        ok = length == size and actual == target
        print(name, length, actual, "通过" if ok else "不符")
        failed |= not ok
    except OSError as err:
        print(name, "读取失败", err.errno)
        failed = True
sys.exit(int(failed))
PY
```

只交付校验通过且经保密审查的原件，附检查结果。不符时保留现场，报告实测值或缺失原因，不要重新生成。哈希用于识别文件，不能替代保密审查。

若只能沿用原分块，且确认**分块边界和编号完全未变**，首次汇总补第 **1–8/10** 块，合并汇总补第 **4/11** 块。逐块标明相对路径、序号和总块数，保留原始字节和 LF 换行。若无法确认边界，须发送两份完整文件或各自的全套新分块，不能混拼新旧块。接收端按原文件长度和 SHA-256 再验。

## 2. 必需 · 两个固定提交与运行现场

### 2.1 核验提交、父提交及完整差异

使用 Bash。基准为 AS3 登记提交，运行提交为当次记录的合并提交。即使当前分支已更新，也不得将任一端换成 `HEAD`、分支名或新合并的提交。固定比较方向为基准到运行提交，使用两个完整提交号直接比较两棵树，范围为 `work2 scripts configs research tests`，不含 `docs` 和未提交文件。

下列命令在子 shell 内执行，禁止 Git 传输和隐式取回对象。终端仅显示核查摘要和本机临时补丁位置，不显示补丁内容。若对象缺失或命令失败，停止这项核验并说明原因，不要补拉、切分支或改写历史。若祖先检验返回 1，记录异常并保留两端的实际差异。

```bash
(
  set -eu
  export GIT_ALLOW_PROTOCOL='' GIT_NO_LAZY_FETCH=1 GIT_OPTIONAL_LOCKS=0 GIT_NO_REPLACE_OBJECTS=1
  base=9314f6fcb47efe82286db9ab86f0dbf9fb9b6484
  run=0fdb00506aac0ecda472a6856534ca96fd044b6b
  scope=(work2 scripts configs research tests)
  prefix=$(git rev-parse --show-prefix)
  test -z "$prefix" || { echo '请在仓库根目录执行'; exit 1; }
  git cat-file -e "$base^{commit}"
  git cat-file -e "$run^{commit}"
  shallow=$(git rev-parse --is-shallow-repository)
  printf '是否为浅仓库 %s\n' "$shallow"
  git --no-pager rev-list --parents -1 "$run"
  rc=0
  git merge-base --is-ancestor "$base" "$run" || rc=$?
  printf '祖先检查返回码 %s\n' "$rc"
  test "$rc" -le 1 || exit "$rc"
  git --no-pager diff --no-color --no-ext-diff --no-textconv --no-renames --ignore-submodules=none --shortstat \
    "$base" "$run" -- "${scope[@]}"
  umask 077
  folder=$(mktemp -d)
  patch="$folder/as3.patch"
  git --no-pager diff --no-color --no-ext-diff --no-textconv --no-renames \
    --ignore-submodules=none --full-index --binary --patch \
    "$base" "$run" -- "${scope[@]}" > "$patch"
  printf '仅本机查看补丁位置，勿转发该路径 %s\n' "$patch"
  (cd "$folder" && wc -c as3.patch && sha256sum as3.patch)
)
```

- 返回码 0 表示基准是运行提交的祖先，1 表示在可见历史中未找到祖先关系。若为浅仓库，不能据返回码 1 断定两者在完整历史中无祖先关系。两者都不能单独证明运行时工作区状态。请附父提交号，结合当时记录说明合并来源、为何未按原指南只做快进、是否解决过冲突及是否影响执行代码。没有记录就注明未知。
- 请在本地审查补丁后，交付**上述五个目录范围的完整 diff**、补丁字节数、SHA-256 和核验结果。统计、文件列表、节选都不能替代完整补丁。无差异时明确注明。检查覆盖新增、删除、重命名两端和二进制内容。补丁可能包含非公开源码、本地配置、凭据或身份信息，不要将其直接打印到共享会话。
- 若任一部分无权外发、含敏感信息或无法审查，保留原补丁在本地，说明受限类别和未核验范围。只可提供获准的脱敏部分，须标明不完整并单列其哈希，不得把脱敏件当作完整原件。失败产生的临时文件不能交付。

### 2.2 运行时工作区

按 A、B、裁判和 CPU 再分析分别填写。可引用当时已保存的状态快照、启动记录或审计记录的脱敏摘要。不要传完整日志。

| 阶段 | 实际提交及证据来源 | 已暂存 | 未暂存 | 未跟踪或被忽略且参与运行的文件 | 配置变化与影响 |
|---|---|---|---|---|---|
| 每个阶段填一行 | 写明运行时记录或事后说明 | 有／无／无法追溯 | 有／无／无法追溯 | 同左 | 只写功能和影响 |

单独说明裁判本地路径调整是否仅涉及资源位置，是否改动模型版本、提示、评判或分析逻辑。不要提供实际路径和配置原文。没有运行时记录就填“无法追溯”。运行期间没有提交也不能证明当时工作区干净。

如需补查**当前**状态，可在本机执行下列只读命令。输出仅用于本地核对，回传时只写“当前快照”及脱敏摘要，不能用它代填历史状态。

```bash
(
  set -euo pipefail
  export GIT_ALLOW_PROTOCOL='' GIT_NO_LAZY_FETCH=1 GIT_OPTIONAL_LOCKS=0
  git rev-parse --verify HEAD
  git -c core.fsmonitor=false --no-pager status --porcelain=v1 -z --no-renames \
    --untracked-files=all --ignore-submodules=all -- work2 scripts configs research tests |
    python3 -I -c 'import collections, sys
counts = collections.Counter(row[:2] for row in sys.stdin.buffer.read().split(b"\0") if row)
print("当前状态码及条数", sorted(counts.items()))'
)
```

状态码第一位对应暂存区，第二位对应工作树，`??` 表示未跟踪。该快照只覆盖列出的目录，不含 Git 忽略的文件和子模块内部状态。仅在管道成功时解释计数。

## 3. 按需 · P2 是否命中答案

仅在需要解决主填充匹配疑问时进行，使用现有记录在厂内做 CPU 核对。对照 `research/AS3_PROTOCOL.md` 第 1、3、6 节及 `work2/placebo.py` 的 `neutral_instruction`、`contains_answer`。已有 CSV 中 P2 的 `leaks` 空白不能当作已查零命中。

1. 以 A 的原措辞状态为范围，复查用 `perm1_review` 对 `perm1_neutral`，反思用 `perm1_reflect` 对 `perm1_neutral_reflect`。按智能体、数据集、题、轮次在本地匹配原运行记录。只检查**实际插入的对应 P2 文字**。不得套用其他填充的标记或用模板推测。
2. 在本地按当时的 `contains_answer` 规则匹配，任一非空归一化答案别名作为完整归一化短语出现即记该状态命中一次。缺实际文字、答案依据或唯一配对时列为无法检查。仅从涉及该填充的对比剔除命中，检查不全时只报告可核子集与缺失范围，不能推算全体。
3. 沿用主实验的 EM（`raw`）和 H（`sem`）各自的 D/S 分组。D 修复差为提示正确率减填充正确率，S 伤害差为填充正确率减提示正确率。沿用 A 的原状态权重，双稳定抽样状态按该智能体可用数除以抽中数，其余权重为 1。另报等权 S 时单独标明。
4. 按数据集分层，按题聚类，同题的智能体与轮次共同重抽 2,000 次，种子 42。沿用 `work2/as3.py` 中 `Boot` 的原分组抽样框，每次在有效配对上计算差值，给出 2.5% 和 97.5% 分位数。无法计算就说明原因。

**仅回传匿名汇总**，按提示 × 口径 × D/S 分行。列出应查数、有效检查数、无法检查数、命中数、剔除后有效状态数及题数、剔除前后差值和各自 95% 区间（百分点）、权重口径。不要提供逐题记录、题号、文本、答案别名、命中片段或人工标签。

## 4. 按需 · 旧配方配对区间

需要重建旧表时，请提供实际使用且获准分享的分析脚本及参数。历史线索为 `scripts/acl_fam1_matched.py`，请核实实际文件名、版本和依赖。找不到时写“未找到”，不要以新写的脚本替代原实现。若脚本可分享，先审查源码、注释、默认参数与路径，说明原件或脱敏副本，附交付件 SHA-256。不得执行来源不明的旧脚本。

- 给出脱敏调用方式、实际生效参数（含默认值）、输入版本和文件哈希、软件及随机数库版本。说明冻结题与扩展题集 E 如何分开、配方如何配对、共享状态键及重复或缺失处理、各模型如何划 D/S、提示减填充及模型间相减方向。
- 明确抽样单位和抽样框、纳入或剔除时点、题与智能体排序、分层、同题跨模型是否同步抽样、随机数生成器、实际种子及何时重置、重抽方法和次数、空分母处理、分位数算法及舍入顺序。
- `research/FAM1_PROTOCOL.md` 的 F8 可供对照，旧表的事后逐配方分析须以当时实现为准。不能从登记默认值反推运行参数。脚本受限时只给获准的算法说明和可确认参数，注明无法复核的部分。

## 5. 默认跳过 · 裁判逐状态资料

仅在**确需独立复算且已另获相应数据提供许可**时，从已有判分中导出经审查的最小脱敏统计输入。仅引用已有汇总时到此结束，不重判。遵守 `research/AS3_PROTOCOL.md` 第 5 节与 `work2/judge.py` 的分组和验收规则。

- 经许可的逐状态表只保留匿名分层和题簇编号、匿名智能体与轮次索引，以及七臂的机器判分。题簇在各智能体和轮次间保持一致，不给原题号或映射表。臂顺序为 `clean_a`、`perm_1`、`perm_2`、`perm1_review`、`perm1_neutral`、`perm1_reflect`、`perm1_neutral_reflect`。说明 EM、H 和裁判计分编码、未作答、无法判断与缺失的处理，确保能区分主分析和去掉无法判断的分析。
- 验收只给按判分变化方向（放宽、下调、相同、未知）汇总的共识类别与裁判判分交叉计数，列共识样本数、一致和不一致数、无法判断数及其计入方式。不得关联逐状态表。不要交付任何逐条人工标签、标注者记录或盲标材料。若去标识后仍可识别或许可范围不明，停止该项并说明限制。

**发送前逐件检查。** 不发 `outputs/judge/` 内文件、题文、答案、模型生成文本、盲标文件、人工标签、本地配置、账号、个人信息、主机信息、内网地址、绝对路径、凭据或密钥。不要打包整个目录。按项注明已提供、缺失、无法追溯、受限或未请求，附可核验的文件长度和哈希。
