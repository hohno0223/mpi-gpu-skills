# MPI・GPU・Julia のスキル集

[English](README.md)

GPU を使う MPI プログラムを、複数ノードのクラスターで動かし、測り、調整するための知見と道具を、AI エージェントのスキルにまとめたもの。Julia で書いた格子 QCD の Dirac 演算子（ステンシル計算）のベンチマークを、2026年12月に3種類の GPU システムで実行したときの実測にもとづく。

- 1ノードに H100 PCIe 1基（Open MPI 5.0.10、UCX 1.19.1）
- 1ノードに GH200 1基（HPC-X 2.25.1 = Open MPI 4.1.9a1、UCX 1.21.0）
- 1ノードに MI300A APU 4基（Open MPI 5.0.10、UCX 1.19.0）

いずれも InfiniBand NDR でつながる。特定のセンターや計算機には依存しない。キュー、モジュール、資源指定、予算は、利用するセンターの案内に従う。

## スキルの一覧

| スキル | 対象 | 使う場面の例 |
| --- | --- | --- |
| [`mpi-gpu-hpc`](skills/mpi-gpu-hpc/SKILL.md) | 言語を問わない MPI + GPU | 2ノードにしたら遅くなった。集団通信だけが GPU バッファで落ちる。HCA を指定したら遅くなった。GPUDirect RDMA が本当に使われているか知りたい。`MPI_Init` が戻らない。スケーリング測定を計画したい |
| [`julia-mpi-gpu`](skills/julia-mpi-gpu/SKILL.md) | Julia（MPI.jl、CUDA.jl、AMDGPU.jl） | ジョブが起動しない。`Caught signal 11` で落ちる。GPU 配列を MPI に渡すと落ちる、または止まる。ランクが違う GPU を使う。ジョブで別の Julia が動く。JACC.jl のカーネルが 1 GPU で遅い |

`julia-mpi-gpu` は、言語に依存しない部分を `mpi-gpu-hpc` に任せているので、2本を一緒に入れる。`mpi-gpu-hpc` は単独でも使える。

各スキルは、症状から節を引く表と、「最初にこの順で」の手順で始まる。どの知見にも、確認したときのソフトウェアの版を付けている。MPI や UCX の版で結果が変わることが多いので、自分の環境で確かめる前提の「まず疑う点」として使う。

## 入れ方

各スキルはフォルダー1つで、`SKILL.md`（先頭に名前と説明）と、同梱のスクリプトや参照資料からなる。エージェントごとに、プラグインとフォルダーのコピーのどちらか一方で入れる（両方で入れると、エージェントの一覧に各スキルが2回、うち1回は `mpi-gpu:<名前>` として出る）。

- **Claude Code（プラグインとして）：** このリポジトリは Claude Code の marketplace を兼ねている。Claude Code の中で次を実行すると、2本がまとめて入る。

  ```
  /plugin marketplace add hohno0223/mpi-gpu-skills
  /plugin install mpi-gpu@hohno0223-skills
  ```

  Claude Code 2.1.275 以降なら `/plugin install mpi-gpu --marketplace hohno0223/mpi-gpu-skills` の1行でもよい。更新は `/plugin` から行う（第三者の marketplace は自動更新が既定で off）。プラグインとして入れたスキルは `mpi-gpu:mpi-gpu-hpc`、`mpi-gpu:julia-mpi-gpu` という名前になる。
- **Claude Code（フォルダーをコピー）：** スキルのフォルダーを、個人用なら `~/.claude/skills/` に、プロジェクト用ならリポジトリの `.claude/skills/` にコピーする。

  ```bash
  git clone https://github.com/hohno0223/mpi-gpu-skills.git
  mkdir -p ~/.claude/skills
  cp -r mpi-gpu-skills/skills/mpi-gpu-hpc mpi-gpu-skills/skills/julia-mpi-gpu ~/.claude/skills/
  ```

  エージェントは説明文を見て、関係する質問のときにスキルを読み込む。名前で頼んでもよい（例：「mpi-gpu-hpc のスキルで2ノードの遅さを調べて」）。
- **Codex：** 同じリポジトリが Codex のプラグインの marketplace としても使える（Codex CLI 0.146 で確認）。ターミナルで次を実行する。

  ```bash
  codex plugin marketplace add hohno0223/mpi-gpu-skills
  codex plugin add mpi-gpu@hohno0223-skills
  ```

  更新は `codex plugin marketplace upgrade` のあと、`codex plugin add` の行をもう一度実行する。スキルの名前は同じく `mpi-gpu:mpi-gpu-hpc`、`mpi-gpu:julia-mpi-gpu` になる。フォルダーをコピーする場合は `~/.agents/skills/` に置く。
- **Antigravity：** Antigravity の CLI は、手元に clone したこのリポジトリを Claude Code のプラグインとして取り込める（`agy` 1.1.15 で確認）。

  ```bash
  git clone https://github.com/hohno0223/mpi-gpu-skills.git
  agy plugin install mpi-gpu-skills
  ```

  更新は、clone したフォルダーで `git pull` を実行し、install の行をもう一度実行する。フォルダーをコピーする場合は `~/.agents/skills/` に置く。
- **同じ形式のスキル（[Agent Skills](https://agentskills.io)）を読めるほかのエージェント：** `skills/` の下の各フォルダーを、そのエージェントのスキル用フォルダーに置く。claude.ai や Claude Desktop では、スキルのフォルダーを ZIP にしてアップロードできる。
- **エージェントを使わない場合：** `SKILL.md` はそのまま読める Markdown で、スクリプトは単独で実行できる。

## 同梱のスクリプト

Julia のスクリプトは、システムの MPI を使うよう MPIPreferences を設定した環境（`--project=<env>`）で動かす。

| スクリプト | 内容 |
| --- | --- |
| `skills/mpi-gpu-hpc/scripts/rank_topology.sh` | ランクごとのホスト、CPU、NUMA、見える GPU、近い HCA、`UCX_NET_DEVICES` を表示する。AMD では APU を UUID で照合する。MPI ライブラリは不要 |
| `skills/julia-mpi-gpu/scripts/gpu_mpi_diag.jl` | ホストバッファの集約、GPU バッファの点対点、`Allreduce!`・`Bcast!` を 4 KiB〜32 MiB で順に試し、最初に壊れる経路を示す |
| `skills/julia-mpi-gpu/scripts/rank_wrapper.sh` | `mpirun` と `julia` の間に置き、ランクごとに GPU、HCA、depot、コアダンプの設定をしてから `exec` する |
| `skills/julia-mpi-gpu/scripts/mpi_bw.jl` | 2ランク間の双方向帯域を、halo 交換と同じ形（2 Isend + 2 Irecv）で GPU とホストのバッファについて測る |
| `skills/julia-mpi-gpu/scripts/gdr_check.sh` | GPUDirect の部品を確かめ、CUDA.jl のメモリプールの有無で `mpi_bw.jl` を比べて判定を出す |
| `skills/julia-mpi-gpu/scripts/gc_signal_test.jl` | Julia の GC のシグナルで UCX がランクを落とすかを確かめる |
| `skills/julia-mpi-gpu/scripts/drop_ld_entries.sh` | サイトのモジュールが入れた `LD_LIBRARY_PATH` の項目のうち、衝突するものを正規表現で外す |
| `skills/julia-mpi-gpu/scripts/jacc_launch_override.jl` | パッケージやアプリケーションを書き換えずに、JACC.jl のカーネルのレジスター上限やブロック・ワークグループの大きさを変えて実行する（環境変数 `JACC_MAXREGS`、`JACC_THREADS`、`JACC_MAXTHREADS`） |

使い方の例：

```bash
# ランクの配置を確かめる（アプリと同じ mpirun のオプションで）
mpirun -np 8 --map-by ppr:1:numa --bind-to numa bash skills/mpi-gpu-hpc/scripts/rank_topology.sh

# GPU バッファの MPI を診断する（1ノード、次に2ノード。止まることがあるので timeout を付ける）
timeout 600 mpirun -np 2 --map-by ppr:1:node --bind-to none \
    bash skills/julia-mpi-gpu/scripts/rank_wrapper.sh \
    julia --project=<env> skills/julia-mpi-gpu/scripts/gpu_mpi_diag.jl cuda
```

各スクリプトの先頭のコメントに、引数と環境変数の説明がある。

## 確かめた環境

- Julia 1.13、MPI.jl 0.20、MPIPreferences 0.1
- CUDA.jl 6.5〜6.6、AMDGPU.jl 2.9〜2.13
- JACC.jl 1.4〜1.5（測定したアプリケーションの GPU カーネル）
- Open MPI 5.0、HPC-X 2.25.1（Open MPI 4.1.9a1）、UCX 1.19〜1.21。手元の確認では MPICH も使った。

どのスクリプトを、どのハードウェアと版で動かしたかは、各 `SKILL.md` の末尾の「Bundled files」に書いてある。

## 注意

- 記載は2026年12月時点の実測である。版が上がると症状や効果が変わることがあるので、使う前に自分の環境で確かめる。
- 時間や速度向上の値は、その環境と負荷での一例である。同じ設定でも、ジョブ間の差は、システムによって 2% 未満から 28% まであった（90 パーセンタイル）。小さい差を比べるときは、別のジョブで繰り返す。
- ネットワークアダプターの絞り込みなど、センターの既定と異なる設定は、本番で使う前にセンターに確かめる。
- 同梱のスクリプトは共有の計算機で動かすことを想定している。センターの利用規則に従い、まず小さい資源と短い時間で試す。
- 本スキルは個人の成果であり、謝辞に挙げたセンター、各ソフトウェアの開発元、Anthropic が提供・保証するものではない。内容とスクリプトは無保証で提供する（[LICENSE](LICENSE)）。
- 誤りの指摘や提案は、GitHub の Issues で受け付ける。

## 関連資料

- MPI.jl：https://github.com/JuliaParallel/MPI.jl
- CUDA.jl：https://github.com/JuliaGPU/CUDA.jl
- AMDGPU.jl：https://github.com/JuliaGPU/AMDGPU.jl
- JACC.jl：https://github.com/JuliaORNL/JACC.jl
- UCX：https://github.com/openucx/ucx

## 謝辞

本スキルの測定結果は、筑波大学計算科学研究センターの学際共同利用プログラム（Pegasus、Sirius、Miyabi（JCAHPC））を利用して得られたものです。スキルの文章とスクリプトの作成には、AI アシスタントの Claude Opus 5.5（Anthropic）を用いました。測定値は著者が実機で取得し、記述は測定記録と照合しました。著者は内容を確認して必要に応じて修正しており、内容の責任は著者にあります。

## ライセンス

MIT ライセンス（[LICENSE](LICENSE)）。各スキルのフォルダーにも同じ LICENSE を置いている。`skills/julia-mpi-gpu/scripts/jacc_launch_override.jl` の一部は JACC.jl（MIT ライセンス、Copyright (c) 2023 UT-BATTELLE, LLC）のコードを改変したもので、その表示をスクリプトの冒頭に残している。
