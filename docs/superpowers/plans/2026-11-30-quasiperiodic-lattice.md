# 准周期晶格支持 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在保留四方晶格的前提下,为静态(`fix_lattice/`)和动态(`dynamic_ref/`)两个随机游走 MSD 模拟器新增准周期晶格支持,数据来自 `.jl` 生成并转换而来的 `.qp` 文件。

**Architecture:** 新增一个把 JSON 转成纯文本 `.qp` 的 Python 脚本;把 C++ 的格点坐标与游走位移从整数泛化为 double、邻居表从定长数组改为 `std::vector`;静态侧新增 `quasiperiodic_lattice` 加载器(读 `.qp` + 按概率 p 键稀释),动态侧新增基于任意图的键存储/局域 MC 更新/游走(更新率按边数 E 泛化)。四方路径与现有 CLI 全部保留。

**Tech Stack:** C++14(静态)/ C++11(动态)、CMake ≥ 3.17、g++;Python 3 + NumPy(转换与聚合);pytest(Python 测试)。

---

## 范围与约定(务必先读)

- **保留四方晶格**:`square_lattice(...)`、`--periodic`、动态 `--m` 路径全部保留。准周期是新增选项。
- **准周期无 PBC**:自然边界,不环绕、不反射、不吸收;某步相邻键全关则原地停。
- **键稀释 p 保留**;动态更新率 `n_update_mean = E / tau`(E = 图的边数)。
- **v1 范围限制(YAGNI)**:静态的 `--gs`、动态的 `--do-mmsd`/`--do-gs`/`--do-sogs` 等方向性统计在 v1 保持**四方专用**。当这些选项与准周期输入同时出现时,程序**报错并提示** "directional Gs/MMSD not supported for quasiperiodic lattices in this version"。准周期支持:静态默认增量 MSD、动态默认 EMSD。
- **报告键数**:两个程序运行时打印格点数与开启键数。
- **坐标用 double**:四方坐标恰为整数值,存为 double 不影响其行为。

## 文件结构(先锁定)

**新增**
- `convert_quasiperiodic.py`(仓库根):JSON → `.qp` 转换 + 校验。
- `tests/test_convert_quasiperiodic.py`(仓库根):转换脚本单元测试。
- `fix_lattice/tests/data/tiny.qp`:4 格点小测试图(手写)。
- `dynamic_ref/tests/data/tiny.qp`:动态侧 4 格点小测试图。

**修改**
- `fix_lattice/lattice.h`:`Vertex` 坐标→double、邻居→`std::vector`;`Walker` 位移→double;`Lattice` 增加 periodic 标记;新增 `quasiperiodic_lattice` 声明;`add_edge` 适配 vector。
- `fix_lattice/lattice.cpp`:`square_lattice`/`print_edgelist`/`size`/`bfs`/`write_lattice`/`read_lattice` 适配;新增 `quasiperiodic_lattice` 与 `.qp` 读取。
- `fix_lattice/main_increment.cpp`:`Statistic` 加 double 采样;`move_index` 用 double 且准周期不环绕;CLI 新增 `--input *.qp`、`--p`、多文件轮流;报告格点/键数;`--gs` 与准周期互斥报错。
- `dynamic_ref/main_localmc_pbc.cpp`:新增图结构与 `.qp` 加载;`build_edges`/`local_mc_update`/`init_walkers`/`walkers_step` 泛化到图;位移→double;EMSD 用 double;`n_update_mean=E/tau`;CLI `--input *.qp`;报告键数;MMSD/Gs 与准周期互斥报错。
- `README.md`:准周期用法、`.qp` 格式、无 PBC、E 泛化、可比性脚注。
- `fix_lattice/submit_sweep.sh`、`dynamic_ref/submit_valley_study_size1.sh`:增加 `.qp` 用法示例(最小改动)。

---

## Task 1: `.qp` 转换脚本

**Files:**
- Create: `convert_quasiperiodic.py`
- Test: `tests/test_convert_quasiperiodic.py`

`.qp` 文件格式:
```
N E
x_0 y_0
...            # 共 N 行,0-based,double 坐标
i j            # 共 E 行,i < j,去重无向边,0-based
```

- [ ] **Step 1: 写失败测试**

`tests/test_convert_quasiperiodic.py`:
```python
import json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "convert_quasiperiodic.py"

def _write_inputs(tmp_path):
    # 3 sites, 1-based connections, mutual edges: 1-2, 2-3
    sites = [["0.0", "0.0"], ["1.0", "0.0"], ["1.0", "1.0"]]
    conns = {"1": [2], "2": [1, 3], "3": [2]}
    (tmp_path / "sites.json").write_text(json.dumps(sites))
    (tmp_path / "conns.json").write_text(json.dumps(conns))

def test_convert_basic(tmp_path):
    _write_inputs(tmp_path)
    out = tmp_path / "out.qp"
    subprocess.run(
        [sys.executable, str(SCRIPT),
         "--sites", str(tmp_path / "sites.json"),
         "--connections", str(tmp_path / "conns.json"),
         "--output", str(out)],
        check=True)
    lines = out.read_text().strip().splitlines()
    assert lines[0] == "3 2"               # N E
    assert lines[1].split() == ["0.0", "0.0"]  # site 0 coords
    edges = sorted(tuple(map(int, l.split())) for l in lines[4:])
    assert edges == [(0, 1), (1, 2)]       # 0-based, i<j, deduped
```

- [ ] **Step 2: 运行确认失败**

Run: `python -m pytest tests/test_convert_quasiperiodic.py -q`
Expected: FAIL（`convert_quasiperiodic.py` 不存在 / 调用报错）

- [ ] **Step 3: 写实现**

`convert_quasiperiodic.py`:
```python
#!/usr/bin/env python3
"""Convert quasiperiodic lattice JSON (Lattice_Sites + Lattice_Connections)
into a plain-text .qp file consumed by the C++ simulators.

.qp format:
    N E
    x_0 y_0        (N lines, 0-based, double coords)
    i j            (E lines, i < j, deduplicated undirected edges, 0-based)
"""
import argparse
import json


def convert(sites_path, conns_path, out_path):
    with open(sites_path) as f:
        sites = json.load(f)
    with open(conns_path) as f:
        conns = json.load(f)

    n = len(sites)
    coords = [(float(a), float(b)) for a, b in sites]

    # Connections use 1-based indices; build deduplicated undirected edge set.
    edges = set()
    adj = {int(k) - 1: {int(x) - 1 for x in v} for k, v in conns.items()}
    for i, nbrs in adj.items():
        for j in nbrs:
            if not (0 <= i < n and 0 <= j < n):
                raise ValueError("edge index out of range: %d-%d" % (i, j))
            if i == j:
                continue
            if i not in adj.get(j, set()):
                raise ValueError("asymmetric edge: %d -> %d" % (i, j))
            edges.add((i, j) if i < j else (j, i))

    edges = sorted(edges)
    with open(out_path, "w") as f:
        f.write("%d %d\n" % (n, len(edges)))
        for x, y in coords:
            f.write("%r %r\n" % (x, y))
        for i, j in edges:
            f.write("%d %d\n" % (i, j))
    return n, len(edges)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", required=True)
    ap.add_argument("--connections", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    n, e = convert(args.sites, args.connections, args.output)
    print("wrote %s: %d sites, %d edges" % (args.output, n, e))


if __name__ == "__main__":
    main()
```

注:`%r` 对 `0.0` 会写成 `0.0`(测试据此断言);对真实高精度坐标会写成足够精度的 double 字面量,C++ `>>` 可解析。

- [ ] **Step 4: 运行确认通过**

Run: `python -m pytest tests/test_convert_quasiperiodic.py -q`
Expected: PASS

- [ ] **Step 5: 用真实数据生成 `.qp` 并校验**

Run:
```bash
python convert_quasiperiodic.py \
  --sites "Lattice_Sites(1).json" \
  --connections "Lattice_Connections(1).json" \
  --output lattice.qp
head -1 lattice.qp
```
Expected: 输出 `wrote lattice.qp: 5342 sites, 10527 edges`,且 `head -1` 为 `5342 10527`。

- [ ] **Step 6: 提交**

```bash
git add convert_quasiperiodic.py tests/test_convert_quasiperiodic.py
git commit -m "feat: add quasiperiodic JSON -> .qp converter

Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

---

## Task 2: 静态核心结构泛化(`lattice.h`)

**Files:**
- Modify: `fix_lattice/lattice.h`

- [ ] **Step 1: 改 `Vertex`/`Walker`/`Lattice`/`add_edge`,加 `quasiperiodic_lattice` 声明**

`Vertex` 改成:
```cpp
struct Vertex {
    double x, y;
    std::uint8_t self_edge_count;
    std::vector<std::uint32_t> neighbor_indices;
    Vertex() : x(0.0), y(0.0), self_edge_count(0), neighbor_indices() {}
    Vertex(double x, double y) : x(x), y(y), self_edge_count(0), neighbor_indices() {}
    std::uint32_t neighbor_count() const {
        return static_cast<std::uint32_t>(neighbor_indices.size());
    }
};
```

`Walker` 改成:
```cpp
struct Walker {
    std::uint32_t current_index;
    double dx, dy;
    Walker() : current_index(0), dx(0.0), dy(0.0) {}
    explicit Walker(std::uint32_t idx) : current_index(idx), dx(0.0), dy(0.0) {}
};
```

`add_edge` 改成基于 vector:
```cpp
inline void add_edge(Graph &g, const std::uint32_t ui, const std::uint32_t vi) {
    g[ui].neighbor_indices.push_back(vi);
    g[vi].neighbor_indices.push_back(ui);
}

inline void add_edge(Graph &g, const std::uint32_t ui) {
    g[ui].neighbor_indices.push_back(ui);
    g[ui].self_edge_count++;
}
```

`Lattice` 增加 periodic 标记:
```cpp
struct Lattice {
    std::uint32_t m, n;
    bool periodic;
    Graph graph;
};
```

在 `square_lattice(...)` 声明后新增:
```cpp
Lattice quasiperiodic_lattice(const std::string &path, double p, std::mt19937 &gen);
```
确认已 `#include <string>` 与 `#include <vector>`(已存在)。

- [ ] **Step 2: 提交(随 Task 3 一起过编译)**

```bash
git add fix_lattice/lattice.h
git commit -m "refactor: generalize Vertex/Walker to double coords and vector neighbors

Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

---

## Task 3: 适配 `lattice.cpp`(四方路径保持行为)

**Files:**
- Modify: `fix_lattice/lattice.cpp`

说明:把所有 `vertex.neighbor_count`(成员)改成 `vertex.neighbor_count()`(方法);`Vertex(i, j)` 的整数实参隐式转 double,行为不变;聚合初始化 `{m, n, ...}` 补 `periodic`。

- [ ] **Step 1: `square_lattice` 返回值补 periodic**

把结尾 `return {m, n, lattice};` 改为:
```cpp
    return {m, n, periodic, lattice};
```

- [ ] **Step 2: `print_edgelist` 用方法与浮点格式**

```cpp
void print_edgelist(const Graph &lattice) {
    for (std::size_t vertex_index = 0; vertex_index < lattice.size(); ++vertex_index) {
        const Vertex &vertex = lattice[vertex_index];
        printf("(%g %g): (", vertex.x, vertex.y);
        for (std::uint32_t i = 0; i < vertex.neighbor_count(); i++) {
            printf("(%g %g),", lattice[vertex.neighbor_indices[i]].x,
                   lattice[vertex.neighbor_indices[i]].y);
        }
        printf(")\n");
    }
}
```

- [ ] **Step 3: `size(...)` 两个重载改用 `neighbor_count()`**

```cpp
std::uint32_t size(const Graph &lattice) {
    std::uint32_t size = 0;
    for (const auto &v: lattice) size += v.neighbor_count();
    return size / 2;
}

std::uint32_t size(const Graph &lattice, const std::vector<std::uint32_t> &nbunch) {
    std::uint32_t size = 0;
    for (const auto &vi: nbunch) size += lattice[vi].neighbor_count();
    return size / 2;
}
```

- [ ] **Step 4: 两个 `bfs` 改用 `neighbor_count()`**

将两处 `for (std::uint32_t j = 0; j < lattice[u].neighbor_count; j++)` 改为 `... lattice[u].neighbor_count(); ...`。

- [ ] **Step 5: `write_lattice` 改用方法**

将 `for (std::uint8_t b = 0; b < u.neighbor_count; b++)` 改为 `for (std::uint32_t b = 0; b < u.neighbor_count(); b++)`。文件格式(首行 `m n`、随后 `i j` 边)保持不变,仅用于四方 `.edgelist`。

- [ ] **Step 6: `read_lattice` 返回值补 periodic**

把结尾 `return {m, n, graph};` 改为 `return {m, n, false, graph};`。`Vertex(i, j)` 隐式转 double 不变。

- [ ] **Step 7: 新增 `quasiperiodic_lattice` 与 `.qp` 读取**

在文件末尾(`read_lattice` 之后)追加:
```cpp
Lattice quasiperiodic_lattice(const std::string &path, const double p, std::mt19937 &gen) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open .qp file: " + path);
    std::uint32_t num_sites = 0;
    std::uint32_t num_edges = 0;
    file >> num_sites >> num_edges;

    Graph graph(num_sites);
    for (std::uint32_t i = 0; i < num_sites; i++) {
        double x = 0.0, y = 0.0;
        file >> x >> y;
        graph[i] = Vertex(x, y);
    }

    std::uniform_real_distribution<double> bond_dist(0.0, 1.0);
    for (std::uint32_t e = 0; e < num_edges; e++) {
        std::uint32_t u = 0, v = 0;
        file >> u >> v;
        if (bond_dist(gen) <= p) add_edge(graph, u, v);
    }
    file.close();
    // m,n carry site count as a box placeholder; periodic=false => no PBC wrapping.
    return {num_sites, num_sites, false, graph};
}
```
确认文件顶部已 `#include <stdexcept>`;若无则添加。

- [ ] **Step 8: 编译验证**

Run: `cd fix_lattice && bash build.sh 2>&1 | tail -5`
Expected: 编译成功,生成 `build/gnu-linux/lattice_increment`(无 `neighbor_count` 相关错误)。

- [ ] **Step 9: 提交**

```bash
git add fix_lattice/lattice.cpp fix_lattice/lattice.h
git commit -m "feat: add quasiperiodic_lattice loader; adapt lattice.cpp to vector neighbors

Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

---

## Task 4: 静态主程序适配(`main_increment.cpp`)

**Files:**
- Modify: `fix_lattice/main_increment.cpp`

- [ ] **Step 1: `Statistic` 增加 double 采样**

把 `Statistic::sample` 改为接收 double:
```cpp
    void sample(const double value) {
        sum += value;
        sum2 += value * value;
        count++;
    }
```
(调用处传 `dx*dx + dy*dy`;改 double 后数值行为一致。)

- [ ] **Step 2: `move_index` 用 double,准周期不环绕**

替换为:
```cpp
void move_index(Walker &walker, const Graph &lattice,
                const double box_m, const double box_n, const bool periodic) {
    const Vertex &u = lattice[walker.current_index];
    if (u.neighbor_count() == 0) return;
    std::uniform_int_distribution<std::uint32_t> move_dist(0, u.neighbor_count() - 1);
    const std::uint32_t next_index = u.neighbor_indices[move_dist(gen)];
    const Vertex &v = lattice[next_index];
    double dx = v.x - u.x;
    double dy = v.y - u.y;
    if (periodic) {
        if (dx >  box_m / 2) dx -= box_m;
        if (dx < -box_m / 2) dx += box_m;
        if (dy >  box_n / 2) dy -= box_n;
        if (dy < -box_n / 2) dy += box_n;
    }
    walker.dx += dx;
    walker.dy += dy;
    walker.current_index = next_index;
}
```

- [ ] **Step 3: 新增变量与 `--input *.qp` / `--p` 解析**

在变量声明区新增:
```cpp
    std::vector<std::string> qp_files;   // one or more .qp topology files
    bool quasiperiodic = false;
```
在选项解析里把 `-i/--input` 分支改为:
```cpp
            } else if (arg == "-i" || arg == "--input") {
                const std::string value = require_value(index, arg);
                if (value.size() >= 3 && value.substr(value.size() - 3) == ".qp") {
                    quasiperiodic = true;
                    qp_files.push_back(value);
                } else {
                    input_stem = value;
                    has_input_stem = true;
                }
```
并新增 `--p` 选项:
```cpp
            } else if (arg == "--p") {
                p = std::stod(require_value(index, arg));
```

- [ ] **Step 4: 位置参数校验仅对四方生效 + `--gs` 互斥**

把 `if (!has_input_stem) { ... 解析 m n p ... }` 改为 `if (!has_input_stem && !quasiperiodic) { ... }`。
在解析完成、进入模拟前新增:
```cpp
    if (quasiperiodic && gs_enable) {
        std::cerr << "directional Gs not supported for quasiperiodic lattices in this version"
                  << std::endl;
        return 1;
    }
    if (quasiperiodic && !has_steps) {
        std::cerr << "quasiperiodic input requires --steps" << std::endl;
        return 1;
    }
```

- [ ] **Step 5: 构建晶格与移动调用按模式分派**

把主循环里:
```cpp
        const Lattice lattice =
                has_input_stem
                    ? read_lattice(input_stem + ".edgelist")
                    : square_lattice(m, n, p, periodic, gen);
```
改为:
```cpp
        Lattice lattice{};
        if (quasiperiodic) {
            const std::string &qp = qp_files[lat % qp_files.size()];
            lattice = quasiperiodic_lattice(qp, p, gen);
        } else if (has_input_stem) {
            lattice = read_lattice(input_stem + ".edgelist");
        } else {
            lattice = square_lattice(m, n, p, periodic, gen);
        }
```
把 `move_index(w, graph, m, n);` 改为:
```cpp
                move_index(w, graph,
                           static_cast<double>(lattice.m),
                           static_cast<double>(lattice.n),
                           lattice.periodic && !quasiperiodic);
```

- [ ] **Step 6: 报告格点数与键数**

在 `if (size(graph) == 0) { ... continue; }` 之后加:
```cpp
        std::cerr << "lattice " << (lat + 1) << ": " << order(graph)
                  << " sites, " << size(graph) << " open bonds" << std::endl;
```

- [ ] **Step 7: 更新 usage 文本**

在 `print_usage` 的选项清单中追加:
```cpp
        << "  --input FILE.qp         read a quasiperiodic lattice (.qp); repeatable\n"
        << "  --p VALUE               bond probability for quasiperiodic input\n";
```

- [ ] **Step 8: 编译**

Run: `cd fix_lattice && bash build.sh 2>&1 | tail -5`
Expected: 编译成功。

- [ ] **Step 9: 提交**

```bash
git add fix_lattice/main_increment.cpp
git commit -m "feat: run static simulator on quasiperiodic .qp lattices

Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

---

## Task 5: 静态冒烟测试

**Files:**
- Create: `fix_lattice/tests/data/tiny.qp`

- [ ] **Step 1: 写 4 格点正方形环路 tiny.qp**

`fix_lattice/tests/data/tiny.qp`:
```
4 4
0.0 0.0
1.0 0.0
1.0 1.0
0.0 1.0
0 1
1 2
2 3
0 3
```

- [ ] **Step 2: p=1 跑小规模,确认输出与键数报告**

Run:
```bash
cd fix_lattice
./build/gnu-linux/lattice_increment --input tests/data/tiny.qp --p 1.0 \
  --steps 2000 --walkers 50 --lattices 5 -o /tmp/qp_tiny 2>&1 | tail -5
head -3 /tmp/qp_tiny.dat
```
Expected: stderr 打印 `4 sites, 4 open bonds`;`/tmp/qp_tiny.dat` 以 `# dt msd error` 开头,随后数据行,短 dt msd 为正、随 dt 增大趋于饱和。

- [ ] **Step 3: 真实 lattice.qp 跑一次确认不崩**

Run:
```bash
cd fix_lattice
./build/gnu-linux/lattice_increment --input ../lattice.qp --p 0.6 \
  --steps 5000 --walkers 100 --lattices 3 -o /tmp/qp_real 2>&1 | tail -4
head -3 /tmp/qp_real.dat
```
Expected: 打印 `5342 sites, <N> open bonds`(N≈0.6×10527);`.dat` 正常,短时近似线性、长时饱和。

- [ ] **Step 4: 回归四方路径未坏**

Run:
```bash
cd fix_lattice
./build/gnu-linux/lattice_increment 40 40 0.6 --steps 3000 --walkers 50 -o /tmp/sq 2>&1 | tail -3
head -3 /tmp/sq.dat
```
Expected: 四方正常运行并产出 `.dat`。

- [ ] **Step 5: 提交**

```bash
git add fix_lattice/tests/data/tiny.qp
git commit -m "test: add quasiperiodic static smoke-test fixture

Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

---

## Task 6: 动态侧 — 图结构与 `.qp` 加载

**Files:**
- Modify: `dynamic_ref/main_localmc_pbc.cpp`

说明:动态程序用 `edges[eidx(i,j,dir,M)]` 存四方键。准周期要引入通用图:边数组 + 每个格点的关联边列表(含对端格点)。新增结构放在 `eidx`/`build_edges` 之前。

- [ ] **Step 1: 新增图结构与加载函数**

在 `static inline int eidx(...)` 之前插入:
```cpp
// ======================================================================
// Quasiperiodic (general graph) support
// ======================================================================
struct QPGraph {
    int num_sites = 0;
    int num_edges = 0;
    std::vector<double> x, y;                   // site coordinates
    std::vector<std::pair<int,int>> edge_ends;  // endpoints (u,v) per edge
    // incidence[s] = list of (edge_index, other_site) for site s
    std::vector<std::vector<std::pair<int,int>>> incidence;
};

static QPGraph load_qp(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open .qp file: " + path);
    QPGraph g;
    f >> g.num_sites >> g.num_edges;
    g.x.resize(g.num_sites);
    g.y.resize(g.num_sites);
    for (int i = 0; i < g.num_sites; ++i) f >> g.x[i] >> g.y[i];
    g.edge_ends.resize(g.num_edges);
    g.incidence.assign(g.num_sites, {});
    for (int e = 0; e < g.num_edges; ++e) {
        int u = 0, v = 0;
        f >> u >> v;
        g.edge_ends[e] = {u, v};
        g.incidence[u].push_back({e, v});
        g.incidence[v].push_back({e, u});
    }
    return g;
}
```
确认文件已 `#include <fstream>`、`<string>`、`<stdexcept>`、`<utility>`、`<vector>`(缺则补)。

- [ ] **Step 2: 编译检查**

Run: `cd dynamic_ref && bash build.sh 2>&1 | tail -5`
Expected: 编译成功(新结构/函数定义但暂未使用)。

- [ ] **Step 3: 提交**

```bash
git add dynamic_ref/main_localmc_pbc.cpp
git commit -m "feat: add general-graph .qp loader to dynamic simulator

Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

---

## Task 7: 动态侧 — 泛化键更新 / 初始化 / 游走(double 位移)

**Files:**
- Modify: `dynamic_ref/main_localmc_pbc.cpp`

- [ ] **Step 1: 新增准周期版 build/update/init/step(与四方版并存)**

在四方 `walkers_step`(约 342 行)之后插入:
```cpp
// ---- Quasiperiodic (general graph) variants ----

static std::vector<uint8_t> build_edges_qp(const QPGraph& g, double p, RNG& rng) {
    std::vector<uint8_t> edges(g.num_edges, 0);
    for (int e = 0; e < g.num_edges; ++e)
        if (to_double(rng()) < p) edges[e] = 1;
    return edges;
}

// Poisson mean selections over E edge slots; flip rules unchanged.
static void local_mc_update_qp(std::vector<uint8_t>& edges,
                               int total_edges,
                               double n_update_mean,
                               double p_target,
                               double gamma,
                               RNG& rng) {
    const int k = std::poisson_distribution<int>(n_update_mean)(rng);
    if (k == 0) return;
    const double q_open  = gamma * (1.0 - p_target);
    const double q_close = gamma * p_target;
    for (int s = 0; s < k; ++s) {
        const int idx = (int)(rng() % (unsigned)total_edges);
        const double r = to_double(rng());
        if (edges[idx] && r < q_open)        { edges[idx] = 0; }
        else if (!edges[idx] && r < q_close) { edges[idx] = 1; }
    }
}

// valid start sites = sites with >=1 incident open edge
static void init_walkers_qp(std::vector<int32_t>& pos,
                            const QPGraph& g,
                            const std::vector<uint8_t>& edges,
                            int N, RNG& rng) {
    std::vector<int> valid;
    valid.reserve(g.num_sites);
    for (int s = 0; s < g.num_sites; ++s) {
        bool open = false;
        for (const auto& ie : g.incidence[s])
            if (edges[ie.first]) { open = true; break; }
        if (open) valid.push_back(s);
    }
    if (valid.empty())
        throw std::runtime_error("No valid start nodes (all sites isolated). Try larger p.");
    const unsigned nv = (unsigned)valid.size();
    for (int a = 0; a < N; ++a) pos[a] = valid[rng() % nv];
}

// one step: choose uniformly among open incident edges; accumulate real displacement
static void walkers_step_qp(std::vector<int32_t>& pos,
                            std::vector<double>& wdx,
                            std::vector<double>& wdy,
                            const QPGraph& g,
                            const std::vector<uint8_t>& edges,
                            int N, RNG& rng) {
    std::vector<std::pair<int,int>> open; // (edge_index, other_site)
    for (int a = 0; a < N; ++a) {
        const int s = pos[a];
        open.clear();
        for (const auto& ie : g.incidence[s])
            if (edges[ie.first]) open.push_back(ie);
        const int k = (int)open.size();
        if (k == 0) continue;
        const int pick = (int)(rng() % (unsigned)k);
        const int other = open[pick].second;
        wdx[a] += g.x[other] - g.x[s];
        wdy[a] += g.y[other] - g.y[s];
        pos[a] = other;
    }
}

static double sample_msd_t0_d(const std::vector<double>& wdx,
                              const std::vector<double>& wdy, int N) {
    double s = 0.0;
    for (int a = 0; a < N; ++a) s += wdx[a] * wdx[a] + wdy[a] * wdy[a];
    return s / N;
}
```

- [ ] **Step 2: 编译检查**

Run: `cd dynamic_ref && bash build.sh 2>&1 | tail -5`
Expected: 编译成功。

- [ ] **Step 3: 提交**

```bash
git add dynamic_ref/main_localmc_pbc.cpp
git commit -m "feat: add quasiperiodic bond-update/init/step with real-valued displacement

Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

---

## Task 8: 动态侧 — CLI 接入与 EMSD(准周期路径)

**Files:**
- Modify: `dynamic_ref/main_localmc_pbc.cpp`

说明:准周期路径只实现**默认 EMSD**。新增 `simulate_one_run_qp`;main 按是否给 `--input *.qp` 分派。

- [ ] **Step 1: `Combo` 增加准周期字段**

在 `struct Combo`(约 92 行)中增加:
```cpp
    std::string qp_path;              // non-empty => quasiperiodic mode
    bool        quasiperiodic = false;
```

- [ ] **Step 2: 抽出可复用的 seed 函数(等价重构,不改种子值)**

现有四方路径用 `c.m`/run 计算 seed(约 877 行的 hash)。把该 hash 抽成:
```cpp
static uint64_t seed_for(const Combo& c, int run_idx) {
    uint64_t h = (uint64_t)g_seed_base;
    h ^= static_cast<uint64_t>(c.m)        * 0x9e3779b97f4a7c15ULL;
    h ^= static_cast<uint64_t>(run_idx + 1)* 0xbf58476d1ce4e5b9ULL;
    // 保留原有其余混合项,保证四方路径种子值不变
    return h;
}
```
并把四方 `simulate_one_run` 内原 seed 计算替换为 `RNG rng(seed_for(c, run_idx));`(数值等价)。
> 实施提示:实现者需对照 877 行附近原 hash 的完整混合项逐项照搬,确保四方结果可复现。

- [ ] **Step 3: 新增 `write_emsd_qp`**

参照现有 EMSD 写出(约 901 行)在其附近新增:
```cpp
static void write_emsd_qp(const Combo& c, int run_idx,
                          const std::vector<std::pair<int64_t,double>>& emsd,
                          int num_sites, int num_edges) {
    char name[512];
    std::snprintf(name, sizeof(name),
        "%s/emsd_qp_p%.3f_tau%d_gamma%d_run%02d.txt",
        g_out_dir_emsd.c_str(), c.p, c.flip_every, c.gamma, run_idx + 1);
    std::ofstream f(name);
    f << "# Ensemble MSD (single origin t=0) -- dynamic quasiperiodic, LOCAL MC, natural boundary\n";
    f << "# sites=" << num_sites << " edges=" << num_edges
      << " p=" << c.p << " tau=" << c.flip_every << " gamma=" << c.gamma << "\n";
    f << "# t MSD_all\n";
    for (const auto& row : emsd) f << row.first << " " << row.second << "\n";
}
```

- [ ] **Step 4: 新增 `simulate_one_run_qp`(仅 EMSD)**

在 `simulate_one_run` 之后新增:
```cpp
static void simulate_one_run_qp(const Combo& c, int run_idx) {
    const QPGraph g = load_qp(c.qp_path);
    const int N = c.n_particles;
    const int total_edges = g.num_edges;
    const double n_update_mean =
        (c.flip_every > 0) ? (double)total_edges / (double)c.flip_every : 0.0;
    fprintf(stderr, "[info] quasiperiodic: %d sites, %d edges, n_update_mean=%.3f per step\n",
            g.num_sites, g.num_edges, n_update_mean);

    std::vector<int64_t> sample_times =
        build_sample_times(c.max_time, g_linear_cutoff, g_log_samples);

    RNG rng(seed_for(c, run_idx));
    auto edges = build_edges_qp(g, c.p, rng);

    std::vector<int32_t> pos(N);
    std::vector<double>  wdx(N, 0.0), wdy(N, 0.0);
    init_walkers_qp(pos, g, edges, N, rng);

    std::vector<std::pair<int64_t,double>> emsd;
    emsd.reserve(sample_times.size() + 1);
    emsd.push_back({0, 0.0});

    size_t next = 0;
    for (int64_t t = 1; t <= c.max_time; ++t) {
        if (n_update_mean > 0.0)
            local_mc_update_qp(edges, total_edges, n_update_mean, c.p, c.gamma, rng);
        walkers_step_qp(pos, wdx, wdy, g, edges, N, rng);
        while (next < sample_times.size() && sample_times[next] == t) {
            emsd.push_back({t, sample_msd_t0_d(wdx, wdy, N)});
            ++next;
        }
    }

    ensure_dirs();
    write_emsd_qp(c, run_idx, emsd, g.num_sites, g.num_edges);
}
```
> 提示:`g_linear_cutoff`、`g_log_samples`、`g_seed_base`、`c.flip_every`(tau)、`c.gamma`、`c.n_particles`、`c.max_time` 均为文件现有全局/字段,沿用即可。

- [ ] **Step 5: CLI `--input *.qp` 解析 + 不支持选项报错**

在参数解析里新增:
```cpp
        else if (strcmp(argv[i], "--input") == 0) { combo.qp_path = argv[++i]; combo.quasiperiodic = true; }
```
解析结束后、首次 `simulate_one_run*` 调用前加:
```cpp
    if (combo.quasiperiodic && (g_do_mmsd || g_do_gs)) {
        fprintf(stderr, "MMSD/Gs not supported for quasiperiodic lattices in this version\n");
        return 1;
    }
```
(若存在 `g_do_sogs`,一并纳入条件。)

- [ ] **Step 6: main 按模式分派**

把调用 `simulate_one_run(combo, run_idx)` 处改为:
```cpp
        if (combo.quasiperiodic) simulate_one_run_qp(combo, run_idx);
        else                     simulate_one_run(combo, run_idx);
```

- [ ] **Step 7: usage 文本补充**

在 usage 字符串追加:
```cpp
        "  --input FILE.qp  run on a quasiperiodic lattice (.qp); EMSD only, no PBC\n"
```

- [ ] **Step 8: 编译**

Run: `cd dynamic_ref && bash build.sh 2>&1 | tail -6`
Expected: 编译成功。

- [ ] **Step 9: 提交**

```bash
git add dynamic_ref/main_localmc_pbc.cpp
git commit -m "feat: run dynamic simulator EMSD on quasiperiodic .qp lattices

Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

---

## Task 9: 动态冒烟测试

**Files:**
- Create: `dynamic_ref/tests/data/tiny.qp`

- [ ] **Step 1: 建目录与 tiny.qp**

`dynamic_ref/tests/data/tiny.qp`:
```
4 4
0.0 0.0
1.0 0.0
1.0 1.0
0.0 1.0
0 1
1 2
2 3
0 3
```

- [ ] **Step 2: 冻结网络(tau=0)跑小规模**

Run:
```bash
cd dynamic_ref
./build/gnu-linux/localmc_pbc --input tests/data/tiny.qp --p 1.0 --tau 0 --gamma 1 \
  --run 1 --max-time 2000 --n-particles 50 --runs-dir /tmp/dyn_qp 2>&1 | tail -5
head -5 /tmp/dyn_qp/emsd_all_localmc_rbc/emsd_qp_*.txt
```
Expected: stderr 打印 `quasiperiodic: 4 sites, 4 edges`;生成 `emsd_qp_*.txt`,注释含 `sites=4 edges=4`,数据首行 `0 0`,随后 EMSD 增长并在小环饱和。

- [ ] **Step 3: 动态更新(tau>0)跑真实 lattice.qp**

Run:
```bash
cd dynamic_ref
./build/gnu-linux/localmc_pbc --input ../lattice.qp --p 0.6 --tau 1000 --gamma 1 \
  --run 1 --max-time 5000 --n-particles 100 --runs-dir /tmp/dyn_qp2 2>&1 | tail -5
head -5 /tmp/dyn_qp2/emsd_all_localmc_rbc/emsd_qp_*.txt
```
Expected: 打印 `5342 sites, 10527 edges`,`n_update_mean≈10.5`;EMSD 文件正常。

- [ ] **Step 4: 不支持选项报错验证**

Run:
```bash
cd dynamic_ref
./build/gnu-linux/localmc_pbc --input ../lattice.qp --p 0.6 --tau 0 --gamma 1 --run 1 \
  --max-time 100 --do-gs 2>&1 | tail -2; echo "exit=$?"
```
Expected: 打印 "MMSD/Gs not supported ..." 且 `exit=1`。

- [ ] **Step 5: 回归四方路径未坏**

Run:
```bash
cd dynamic_ref
./build/gnu-linux/localmc_pbc --m 40 --p 0.6 --tau 1000 --gamma 1 --run 1 \
  --max-time 3000 --n-particles 50 --runs-dir /tmp/dyn_sq 2>&1 | tail -3
```
Expected: 四方 EMSD 正常生成。

- [ ] **Step 6: 提交**

```bash
git add dynamic_ref/tests/data/tiny.qp
git commit -m "test: add quasiperiodic dynamic smoke-test fixture

Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

---

## Task 10: 文档与提交脚本

**Files:**
- Modify: `README.md`
- Modify: `fix_lattice/submit_sweep.sh`
- Modify: `dynamic_ref/submit_valley_study_size1.sh`

- [ ] **Step 1: README 增加准周期章节**

在 `README.md` 适当位置新增:
```markdown
## Quasiperiodic Lattices

Both simulators also run on a quasiperiodic (de Bruijn / Penrose-type) lattice.
Generate it with the Julia script `Reticula_Dict_Sitio-Conexiones(1).jl`, then
convert its JSON output to the plain-text `.qp` format:

    python convert_quasiperiodic.py \
      --sites "Lattice_Sites(1).json" \
      --connections "Lattice_Connections(1).json" \
      --output lattice.qp

`.qp` format: first line `N E` (sites, edges); then `N` lines of `x y` double
coordinates (0-based); then `E` lines of `i j` undirected edges (0-based, i<j).

Static:  `lattice_increment --input lattice.qp --p 0.6 --steps 100000 --walkers 100 --lattices 10`
Dynamic: `localmc_pbc --input lattice.qp --p 0.6 --tau 1000 --gamma 1 --run 1 --max-time 100000`

Notes:
- The quasiperiodic cluster is a finite circle with **no periodic boundaries**;
  MSD saturates at long times (expected finite-size behaviour).
- Bonds are diluted with probability `p`, as for the square lattice.
- The dynamic bond-update rate generalises to `E/tau` (E = number of edges).
- The program prints the number of sites and open bonds at startup.
- The square and quasiperiodic lattices share unit edge length and mean
  coordination ~4, but have different percolation thresholds p_c, so compare
  exponents/shapes directly and treat same-p absolute MSD with that caveat.
- v1 limitation: directional Gs / multi-origin MSD are square-lattice only.
```

- [ ] **Step 2: 提交脚本增加 `.qp` 用法注释**

在 `fix_lattice/submit_sweep.sh` 顶部注释块追加:
```bash
# Quasiperiodic example:
#   lattice_increment --input lattice.qp --p <p> --steps <N> --walkers <W> --lattices <L>
```
在 `dynamic_ref/submit_valley_study_size1.sh` 顶部追加:
```bash
# Quasiperiodic example:
#   localmc_pbc --input lattice.qp --p <p> --tau <tau> --gamma 1 --run <r> --max-time <T>
```

- [ ] **Step 3: 提交**

```bash
git add README.md fix_lattice/submit_sweep.sh dynamic_ref/submit_valley_study_size1.sh
git commit -m "docs: document quasiperiodic lattice usage and .qp format

Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

---

## Task 11: 全量验证与收尾

- [ ] **Step 1: Python 测试全绿**

Run: `python -m pytest -q`
Expected: 包含 `tests/test_convert_quasiperiodic.py` 在内全部通过;原有测试不回归。

- [ ] **Step 2: 两个可执行文件均能构建**

Run:
```bash
cd fix_lattice && bash build.sh 2>&1 | tail -2
cd ../dynamic_ref && bash build.sh 2>&1 | tail -2
```
Expected: 两者均编译成功。

- [ ] **Step 3: 结果合理性复核**

人工检查 Task 5 / Task 9 的 `.dat` / `emsd_*.txt`:短时近似线性、长时饱和;开启键数与 p 一致(≈ p×10527)。

- [ ] **Step 4: 决定 lattice.qp 是否入库**

`lattice.qp` 为可由 JSON 再生的派生产物,加入 `.gitignore`(保留 tests 下的 .qp):
```
# Derived quasiperiodic lattice files (regenerate via convert_quasiperiodic.py)
/lattice.qp
```
Run:
```bash
git add .gitignore
git commit -m "chore: ignore derived lattice.qp

Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
```

- [ ] **Step 5: 推送**

Run: `git push origin main`
Expected: 推送成功。

---

## Self-Review 覆盖检查(作者自查,已完成)

- 数据转换 → Task 1 ✓
- Vertex/Walker/MSD double 化 → Task 2, 3, 4 ✓
- 静态 quasiperiodic_lattice + 键稀释 + 无环绕 + 多文件 → Task 3, 4 ✓
- 报告键数(静态/动态)→ Task 4 Step 6 / Task 8 Step 3-4 ✓
- 动态 E 泛化 + EMSD double + 图更新 → Task 6, 7, 8 ✓
- 自然边界无 PBC(静态 periodic=false;动态无边界排除)→ Task 3, 4, 7 ✓
- 可选统计与准周期互斥报错 → Task 4 Step 4 / Task 8 Step 5 ✓
- 文档与脚本 → Task 10 ✓
- 验证与回归(四方不坏)→ Task 5, 9, 11 ✓
