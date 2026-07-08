#ifndef RAND_H
#define RAND_H

#include <stdint.h>

#define PI 3.14159265359


typedef uint32_t u32;
typedef uint64_t u64;
typedef float f32;

typedef struct {
    u64 state;
    u64 inc;
    
    f32 prev_norm; 
} prng_state;

void prng_seed_r(prng_state* rng, u64 initstate, u64 initseq);
void prng_seed(u64 initstate, u64 initseq);

u32 prng_rand_r(prng_state* rng);
u32 prng_rand(void);

f32 prng_randf_r(prng_state* rng);
f32 prng_randf(void);

f32 prng_rand_norm_r(prng_state* rng ); 
f32 prng_rand_norm(void); 


void plat_get_entropy(void* data , u32 size); 

#endif