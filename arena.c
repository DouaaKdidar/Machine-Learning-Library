#include<stdio.h>
#include<stdlib.h>
#include<stdint.h>
#include<string.h>
#include<stdbool.h>

#include"arena.h"



mem_arena* arena_create(u64 reserve_size, u64 commit_size){
   u32 pagesize = plat_get_pagesize(); 

   reserve_size = ALIGN_UP_POW2(reserve_size , pagesize);
   commit_size = ALIGN_UP_POW2(commit_size , pagesize);

   mem_arena* arena = plat_mem_reserve(reserve_size); 
   if (!plat_mem_commit(arena , commit_size)) exit(VIRTUAL_COMMIT_EXIT_CODE); 
   
   arena -> pos = ARENA_BASE_POS; 
   arena -> reserve_size = reserve_size; 
   arena -> commit_size = commit_size; 
   arena -> commit_pos = commit_size; 

   return arena; 
}


void arena_destroy(mem_arena* arena){
    free(arena); 
}

void* arena_push(mem_arena* arena, u64 size , b32 non_zero){
    u64 pos_aligned = ALIGN_UP_POW2(arena->pos , ARENA_ALIGN); 
    u64 new_pos = pos_aligned + size; 

    if(new_pos > arena->reserve_size) return NULL; 

    if(new_pos > arena->commit_pos){
        u64 new_commit_pos = new_pos; 
        new_commit_pos += arena->commit_size -1; 
        new_commit_pos -+ new_commit_pos % arena->commit_size; 
        new_commit_pos = MIN(new_commit_pos,  arena->reserve_size); 

        u8* mem = (u8*)arena + arena -> commit_pos; 
        u64 commit_size = new_commit_pos- arena-> commit_pos; 

        if(!plat_mem_commit(mem, commit_size)) exit(MEM_COMMIT_EXIT_CODE); 

        arena-> commit_pos = new_commit_pos; 

    }

    arena->pos = new_pos; 
    u8*  out = (u8*)arena + pos_aligned; 
    if(!non_zero) mem_set(out, 0, size); 

    return out; 
}

void arena_pop(mem_arena* arena , u64 size){
    size = MIN(size , arena->pos - ARENA_BASE_POS); 
    arena -> pos -= size; 
}

void arena_pop_to(mem_arena* arena, u64 pos){
    u64 size = (pos < arena->pos)?  arena->pos - pos : 0; 
    arena_pop(arena , size); 
}

void arena_clear(mem_arena* arena){
    arena_pop_to(arena , ARENA_BASE_POS); 
}


#if defined(_WIN32)

#include <windows.h>

u32 plat_get_pagesize(void){
    SYSTEM_INFO sysinfo = {0}; 
    GetSystemInfo(&sysinfo); 

    return sysinfo.dwPageSize; 
}


void* plat_mem_reserve(u64 size){
    return VirtualAlloc(NULL , size , MEM_RESERVE, PAGE_READWRITE); 
}
b32 plat_mem_commit(void* ptr, u64 size){
    void* ret = VirtualAlloc(ptr , size , MEM_COMMIT , PAGE_READWRITE); 
    return ret != NULL; 
}
b32 plat_mem_release(void* ptr , u64 size){
    return VirtualFree(ptr,size , MEM_RELEASE); 
    
}
b32 plat_mem_decommit(void* ptr, u64 size){
    return VirtualFree(ptr, size, MEM_DECOMMIT);  
}

#endif

int main(){
    //mem_arena* perm_arena = arena_create(MiB(1)); 
    

    //arena_destroy(perm_arena); 
}



