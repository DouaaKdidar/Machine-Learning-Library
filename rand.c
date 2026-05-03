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

static u64 MULTIPLIER = 6364136223846793005ULL; 
static u32 STATE_OFFSET = 18u; 
static u32 ROT_OFFSET = 27u;

static prng_state INIT_PRNG_STATE  = {
    0x853c49e6748fea9bULL, 0xda3e39cb94b95bdbULL
}; 


void prng_seed_r(prng_state* rng, u64 initstate , u64 intseq); 
void prng_seed(u64 initstate, u64 initseq); 

u32 prng_rand_r(prng_state* rng); 
u32 prng_rand(void);

f32 prng_randf_r(prng_state* rng); 
f32 prng_randf(void); 

void prng_seed_r(prng_state* rng , u64 initstate , u64 initseq){
    rng->state = 0U; 
    rng->inc = (initseq << 1u) | 1u; 
    prng_rand_r(rng); 
    rng->state += initstate;
    prng_rand_r(rng); 
}



//next state = old state * multiplier + increment
u32 prng_rand_r(prng_state* rng){
    u64 old_state = rng->state; 
    rng->state = (old_state * MULTIPLIER) + rng->inc;
    u32 xor_shifted = ((old_state >> STATE_OFFSET) ^ old_state) >> ROT_OFFSET; 
    u32 rot = old_state >> (32 + ROT_OFFSET); 

    return (xor_shifted >> rot) | (xor_shifted << ((-rot) &31)) ; 
}


void prng_seed( u64 initstate , u64 initseq){
    prng_seed_r( &INIT_PRNG_STATE , initstate, initseq); 
}

u32 prng_rand(void){
    return prng_rand_r( &INIT_PRNG_STATE); 
}

int main(){
    for(u32 i = 0; i < 20 ; ++i){
        printf("%u\n" , prng_rand()); 
    }
    return 0; 
}

f32 prng_randf_r(prng_state* rng){
    return (1.0f * prng_rand_r(rng)) / UINT32_MAX; 
}

f32 prng_randf(void){
    return prng_randf_r(&INIT_PRNG_STATE); 
}
