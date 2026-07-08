#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

#include <math.h>

#include "rand.h"


typedef uint32_t u32; 
typedef uint64_t u64; 

typedef float f32; 


static const u64 MULTIPLIER = 6364136223846793005ULL; 
static const u32 STATE_OFFSET = 18u; 
static const u32 ROT_OFFSET = 27u;
static prng_state INIT_PRNG_STATE  = {
    0x853c49e6748fea9bULL, 0xda3e39cb94b95bdbULL
}; 

 int main(){
    u64 seeds[2] = { 0 }; 
    plat_get_entropy(seeds , sizeof(seeds)); 
    prng_state rng = {
      
    }; 
    prng_seed_r(&rng, seeds[0], seeds[1]); 

    for(int i = 0 ; i < 20 ; ++i){
        printf("%f\n", prng_rand_norm_r(&rng)); 
    }
 }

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



f32 prng_randf_r(prng_state* rng){
    return (1.0f * prng_rand_r(rng)) / UINT32_MAX; 
}

f32 prng_randf(void){
    return prng_randf_r(&INIT_PRNG_STATE); 
}

f32 prng_rand_norm_r(prng_state* rng){
    if(!isnan(rng->prev_norm)){
        f32 out = rng->prev_norm;
        rng->prev_norm = NAN; 
        return out; 
    }

    f32 u1 = 0.0f; 
    do
    {
        u1 = prng_randf_r(rng); 
    }while(u1 == 0.0f); 

    float u2 = prng_randf_r(rng); 

    float mag = 1.f * sqrtf(-2.0*log(u1)); 
    float z0 = mag * cosf(2.0 * PI * u2); 
    float z1 = mag * sinf(2.0 * PI * u2); 

    rng->prev_norm = z1; 
    return z0; 
}

f32 prng_rand_norm(void){
    return prng_rand_norm_r(&INIT_PRNG_STATE); 
}




#if defined(_WIN32)

#include <windows.h>
#include <bcrypt.h>

void plat_get_entropy(void* data , u32 size){
    BCryptGenRandom(NULL, data , size  , BCRYPT_USE_SYSTEM_PREFERRED_RNG); 
}

#elif defined(__linux__) || defined(__APPLE__)

#include <sys/random.h>
#include<errno.h>

void plat_get_entropy(void* data, u32 size){
    u8* buf = (u8*)data; 
    u32 filled = 0; 

    while(filled < size){
    #if defined(__linux__)
    if(getrandom(buf + filled, size - filled, 0) < 0){
        if(errno == EINTR) continue; 
        break; 
    }

    filled += (u32)n; 
    #else 
    u32 chunk = (size - filled) > 256 ? 256 : (size _ filled); 
    if(getentropy(buf + filled, chuck) == -1) break; 
    #endif
    }
}

#endif

