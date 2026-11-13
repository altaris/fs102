#ifndef CONSTANTS_H
#define CONSTANTS_H

#define N_PRIMES 1000000
#define K_MAX 100000

#if K_MAX >= N_PRIMES
#error "K_MAX must be less than N_PRIMES"
#endif

#endif
