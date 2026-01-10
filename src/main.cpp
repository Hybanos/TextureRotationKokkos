#include <Kokkos_Core.hpp>
#include <iostream>
#include <vector>
#include <chrono>
#include <stdio.h>

#define BLOCKS_PER_THREAD (1 << 5) 

using execspace = Kokkos::DefaultExecutionSpace;
using array = Kokkos::View<int *>;
using schedule_policy = Kokkos::RangePolicy<execspace, Kokkos::Schedule<Kokkos::Dynamic>>;

std::vector<int> _X        = {3, 5,  1, 2, 3, 4, 6,  0, 1, 2, 3, 4, 5, 6,  1, 2, 3, 6,  1, 2};
std::vector<int> _Y        = {0, 0,  0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0,  0, 0};
std::vector<int> _Z        = {0, 0,  1, 1, 1, 1, 1,  2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3,  4, 4};
std::vector<int> _rotation = {2, 1,  2, 1, 3, 3, 3,  2, 1, 2, 2, 2, 3, 3,  1, 2, 1, 2,  1, 0};
std::vector<int> _mod      = {4, 4,  4, 4, 4, 4, 4,  4, 4, 4, 4, 4, 4, 4,  4, 4, 4, 4,  4, 4};
// std::vector<int> _X        = {3, 5};//,  1, 2, 3, 4, 6,  0, 1, 2, 3, 4, 5, 6,  1, 2, 3, 6,  1, 2};
// std::vector<int> _Y        = {0, 0};//,  0, 0, 0, 0, 0,  0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0,  0, 0};
// std::vector<int> _Z        = {0, 0};//,  1, 1, 1, 1, 1,  2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3,  4, 4};
// std::vector<int> _rotation = {2, 1};//,  2, 1, 3, 3, 3,  2, 1, 2, 2, 2, 3, 3,  1, 2, 1, 2,  1, 0};
// std::vector<int> _mod      = {4, 4};//,  4, 4, 4, 4, 4,  4, 4, 4, 4, 4, 4, 4,  4, 4, 4, 4,  4, 4};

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

    return result % 4;
}

int main() {
    Kokkos::initialize();

    {
        int xmin = -1 << 18;
        int xmax =  1 << 18;
        int ymin =  62;
        int ymax =  63;
        int zmin = -1 << 18;
        int zmax =  1 << 18;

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

        auto pol = Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {(xtotal + BLOCKS_PER_THREAD - 1) / BLOCKS_PER_THREAD, (ztotal + BLOCKS_PER_THREAD - 1) / BLOCKS_PER_THREAD});

        auto t = std::chrono::high_resolution_clock().now();
        // for (int x = xmin; x < xmax; x++) {
        Kokkos::parallel_for("compute", pol, KOKKOS_LAMBDA(int x, int z) {
            int xcorner = x * BLOCKS_PER_THREAD + xmin;
            int ycorner = ymin;
            int zcorner = z * BLOCKS_PER_THREAD + zmin;

            char data[BLOCKS_PER_THREAD + 6][1][BLOCKS_PER_THREAD + 4];

            for (int xsearch = 0; xsearch < BLOCKS_PER_THREAD + 6; xsearch++) {
                for (int ysearch = 0; ysearch < ytotal; ysearch++) {
                    for (int zsearch = 0; zsearch < BLOCKS_PER_THREAD + 4; zsearch++) {
                        data[xsearch][ysearch][zsearch] = get_rota(xcorner + xsearch, ycorner + ysearch, zcorner + zsearch);
                        if (xcorner + xsearch == -3564 && zcorner + zsearch == 9795) printf("%d\n", data[xsearch][ysearch][zsearch]);
                    }
                }
            }
            for (int xsearch = 0; xsearch < BLOCKS_PER_THREAD; xsearch++) {
                for (int ysearch = 0; ysearch < ytotal; ysearch++) {
                    for (int zsearch = 0; zsearch < BLOCKS_PER_THREAD; zsearch++) {
                        for (int r = 0; r < rotation.extent(0); r++) {

                            int localx = xsearch + X[r];
                            int localy = ysearch + Y[r];
                            int localz = zsearch + Z[r];
                            int m = mod[r];

                            // printf("%d %d\n",data[xsearch][ysearch][zsearch], rotation[r]);
                            if (data[localx][localy][localz] % m != rotation[r]) goto haha;
                        }
                        printf("%i %i %i\n", xcorner + xsearch , ycorner + ysearch, zcorner + zsearch);
                        haha:
                    }
                }
            }
            // printf("%i %i %i\n", xcorner, ycorner, zcorner);

        });

        Kokkos::fence();

        auto t2 = std::chrono::high_resolution_clock().now();
        std::cout << (t2 - t).count() / 1e9 << "s" << std::endl;
        std::cout << total_blocks / (std::chrono::high_resolution_clock().now() - t).count() << "Gbps" << std::endl;
    }

    Kokkos::finalize();
}