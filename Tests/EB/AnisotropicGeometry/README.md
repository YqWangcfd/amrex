# 非等距 EB 几何回归

本测试实际调用 EB2 构建斜平面及其二倍粗化几何，并检查解析几何量。
它不依赖求解器，也不使用源码字符串作为正确性依据。

测试包含二维、三维等距对照，以及网格间距为 \((2,1)\)、\((2,1,1)\) 和 \((2,1,0.5)\) 的非等距单元。
目标单元的物理左下角位于原点，流体区域分别为 \(x+y<a\) 或 \(x+y+z<a\)。
截距小于目标单元的各方向长度，因此目标流体区域为完整单纯形。

在 \(D\) 维中，解析流体体积及各方向物理体积质心为

$$
V_f=\frac{a^D}{D!},\qquad \bar{x}_d=\frac{a}{D+1}.
$$

其中三维 \((2,1,0.5)\) 用例取 \(a=0.4\)，所以体积分数为 \(0.4^3/6\)，物理体积质心为 \((0.1,0.1,0.1)\)。
测试同时检查粗化前后的流体总体积一致、切割面法向有限且单位化。
此外，将 Cartesian 面速度和 EB 面速度设置为同一常向量后，`EB_computeDivergence` 的结果应为零；`FillSignedDistance` 在原点应给出 \(a/\sqrt{D}\)。
误差阈值由 `amrex::Real` 的机器精度确定。

在已配置编译器环境的终端中，可独立构建并运行默认的二维、三维 CPU 测试：

```text
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
```

独立构建默认关闭 MPI、OpenMP、Fortran、粒子和线性求解器，仅启用 EB。
本目录也可由 AMReX 的 `AMReX_ENABLE_TESTS=ON`、`AMReX_TEST_TYPE=All` 测试配置发现。
