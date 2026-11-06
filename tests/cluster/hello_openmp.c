#include <omp.h>
#include <stdio.h>

int main(void) {
    int threads = 0;

    #pragma omp parallel
    {
        #pragma omp atomic
        threads++;
    }

    printf("OpenMP threads=%d\n", threads);
    return threads > 0 ? 0 : 1;
}
