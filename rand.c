#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

#include <math.h>

typedef uint32_t u32; 
typedef uint64_t u64; 

typedef float f32; 

typedef struct {
    u64 state; 
    u64 inc;
} prng_state; 

static u32 MULTIPLIER = 18u; 
static prng_state INIT_STATE  = {
    0x853c49e6748fea9bULL, 0xda3e39cb94b95bdbULL
}; 


void prng_seed_r(prng_state* rng, u64 initstate , u64 intseq); 
void prng_seed(u64 initstate, u64 initseq); 

u32 prng_rand_r(prng_state* rng); 
u32 prng_rand(void); 

void prng_seed_r(prng_state* rng , u64 initstate , u64 intseq){
    rng->state = 0u; 
    rng->inc = (rng->inc << 1u) + 1u; 
    prng_rand_r(rng); 
    rng-> state = initstate;
    prng_rand_r(rng); 
}

u32 prng_rand_r(prng_state* rng){
    u64 old_state = rng->state; 
    rng->state = (old_state << MULTIPLIER) + rng->inc; 
}