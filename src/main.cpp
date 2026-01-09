#include <Kokkos_Core.hpp>
#include <iostream>
#include <vector>
#include <chrono>
#include <stdio.h>

using execspace = Kokkos::DefaultExecutionSpace;
using array = Kokkos::View<int *>;
using schedule_policy = Kokkos::RangePolicy<execspace, Kokkos::Schedule<Kokkos::Dynamic>>;

std::vector<int> _X        = {3, 5,  1, 2, 3, 4, 6,  0, 1, 2, 3, 4, 5, 6,  1, 2, 3, 6,  1, 2};
std::vector<int> _Y        = {0, 0,  0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0,  0, 0};
std::vector<int> _Z        = {0, 0,  1, 1, 1, 1, 1,  2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3,  4, 4};
std::vector<int> _rotation = {2, 1,  2, 1, 3, 3, 3,  2, 1, 2, 2, 2, 3, 3,  1, 2, 1, 2,  1, 0};
std::vector<int> _mod      = {4, 4,  4, 4, 4, 4, 4,  4, 4, 4, 4, 4, 4, 4,  4, 4, 4, 4,  4, 4};

KOKKOS_INLINE_FUNCTION int get_rota(int x, int y, int z) {
    long l = (long)(x * 3129871) ^ (long)z * 116129781L ^ (long)y;
    l = l * l * 42317861L + l * 11L;
    l = l >> 16;

    long multiplier = 0x5DEECE66DL;
    long mask = (1L << 48) - 1;

    long seed = (l ^ multiplier);
    seed = (seed * multiplier + 11L) & mask;
    int next = (int)(seed >> (48 - 31));

    int result = (int) ((4 * (long)next) >> 31);

    return result;
}

KOKKOS_INLINE_FUNCTION void vanillatexture_new(int x, int y, int z, array X, array Y, array Z, array rotation, array mod) {

    for (int r = 0; r < rotation.extent(0); r++) {

        int localx = x + X[r];
        int localy = y + Y[r];
        int localz = z + Z[r];
        int m = mod[r];

        int result = get_rota(localx, localy, localz) % m;

        if (result != rotation[r]) return;
    }
    printf("%i %i %i\n", x, y, z);
}

int main() {
    Kokkos::initialize();

    {
        int xmin = -100000;
        int xmax =  100000;
        int ymin =  62;
        int ymax =  63;
        int zmin = -1000000;
        int zmax =  1000000;

        long xtotal = xmax - xmin;
        long ytotal = ymax - ymin;
        long ztotal = zmax - zmin;

        array X("X", _X.size());
        array Y("Y", _X.size());
        array Z("Z", _X.size());
        array rotation("rotation", _X.size());
        array mod("mod", _X.size());

        auto X_h = Kokkos::create_mirror(X);
        auto Y_h = Kokkos::create_mirror(Y);
        auto Z_h = Kokkos::create_mirror(Z);
        auto rotation_h = Kokkos::create_mirror(rotation);
        auto mod_h = Kokkos::create_mirror(mod);

        for (int i = 0; i < _X.size(); i++) {
            X_h[i] = _X[i];
            Y_h[i] = _Y[i];
            Z_h[i] = _Z[i];
            rotation_h[i] = _rotation[i];
            mod_h[i] = _mod[i];
        }

        Kokkos::deep_copy(X, X_h);
        Kokkos::deep_copy(Y, Y_h);
        Kokkos::deep_copy(Z, Z_h);
        Kokkos::deep_copy(rotation, rotation_h);
        Kokkos::deep_copy(mod, mod_h);

        double total_blocks = xtotal * ytotal * ztotal;
        std::cout << total_blocks / 1e9 << " Gblocks" << std::endl;

        schedule_policy policy = schedule_policy(0, xtotal);
        Kokkos::fence();

        auto t = std::chrono::high_resolution_clock().now();
        // for (int x = xmin; x < xmax; x++) {
        Kokkos::parallel_for("compute", policy, KOKKOS_LAMBDA(int x) {
            for (int y = ymin; y < ymax; y++) {
            x = x + xmin;
                for (int z = zmin; z < zmax; z++) {
                    vanillatexture_new(x, y, z, X, Y, Z, rotation, mod);
                }
            }
        });

        Kokkos::fence();

        auto t2 = std::chrono::high_resolution_clock().now();
        std::cout << (t2 - t).count() / 1e9 << "s" << std::endl;
        std::cout << total_blocks / (std::chrono::high_resolution_clock().now() - t).count() << "Gbps" << std::endl;
    }

    Kokkos::finalize();
}