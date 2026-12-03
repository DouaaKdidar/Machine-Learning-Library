#define _CRT_SECURE_NO_WARNINGS

#include<stdlib.h>
#include<stdio.h>
#include<math.h>

#include"arena.h"


#include "lin_alg.h"


matrix* mat_create(mem_arena* arena , u32 rows , u32 cols){
    matrix* mat = PUSH_STRUCT(arena , matrix);

    mat->rows = rows;
    mat->cols = cols ;
    mat->data = PUSH_ARRAY(arena, f32, (u64)rows * cols);

    return mat;
}

matrix* mat_load(mem_arena* arena , u32 rows , u32 cols , const char* filename){
    matrix* mat = mat_create(arena, rows , cols);

    FILE* f = fopen(filename , "rb");

    fseek(f , 0 , SEEK_END);
    u64 size = ftell(f);
    fseek(f , 0 , SEEK_SET);

    size = MIN(size , sizeof(f32) * rows * cols);

    fread(mat->data , 1 , size , f);

    fclose(f);

    return mat;
}

b32 check_same_dim(matrix* a , matrix* b){
    return !(a->rows != b->rows || a->cols != b->cols);
}

void mat_clear(matrix* mat){
    memset(mat->data , 0 , sizeof(f32) * (u64)mat-> rows * mat-> cols);
}
b32 mat_copy(matrix* dst, matrix* src){
    if(dst->cols != src->cols || dst -> rows != src->rows) return false;

    memcpy(dst->data , src->data , sizeof(f32) * (u64)dst->rows * dst -> cols);
}

void mat_fill(matrix* mat , f32 x ){
    u64 size = mat-> cols * mat -> rows;

    for(u64 i  = 0 ; i < size; ++i){
        (mat->data)[i] = x ;
    }
}

/// @brief matrix arithmetic and mult-var calculus
/// @param out result holding matrix
/// @param a first operand
/// @param b second operand
/// @return the result of the arithmetic op
b32 mat_add(matrix* out , const matrix* a , const matrix* b){
    if(a->rows != b->rows || a->cols != b->cols) return false;
    if(a->rows != out->rows || a->cols != out->cols) return false;

    int size = a -> cols * a -> rows;

    for(u64 i = 0 ; i < size ; ++i){
        out->data[i] = a->data[i] + b->data[i];
    }

    return true;
}
b32 mat_sub(matrix* out , const matrix* a , const matrix* b){
     if(a->rows != b->rows || a->cols != b->cols) return false;
    if(a->rows != out->rows || a->cols != out->cols) return false;

    int size = a -> cols * a -> rows;

    for(u64 i = 0 ; i < size ; ++i){
        out->data[i] = a->data[i] - b->data[i];
    }

    return true;
}
b32 mat_scale(matrix* mat , f32 scalar){
    u64 size = mat-> cols * mat -> rows;

    for(u64 i  = 0 ; i < size; ++i){
        (mat->data)[i] *= scalar ;
    }
}
f32 mat_sum(matrix* mat ){
    f32 sum = 0.f;
    u64 size = mat-> cols * mat -> rows;

    for(u64 i  = 0 ; i < size; ++i){
        sum += (mat->data)[i];
    }
    return sum ;
}

// internal matmul kernels, one per transpose combination (not exported)
static void _mat_mul_nn(matrix* out , const matrix* a , const matrix* b){
    for(u64 i = 0 ; i < out->rows ; ++i){
        for (u64 k = 0 ; k < a->cols; ++k){
        for (u64 j = 0 ; j < out->cols ; ++j ){
                // ith row of a with j th cols of b
                out->data[i * out->cols +  j] +=
                    a->data[i * a ->cols + k]  *
                    b->data[k * b ->cols + j];
            }
        }
    }
}
static void _mat_mul_nt(matrix* out , const matrix* a , const matrix* b){
     for(u64 i = 0 ; i < out->rows ; ++i){
        for (u64 j = 0 ; j < out->cols ; ++j ){
        for (u64 k = 0 ; k < a->cols; ++k){
                // ith row of a with j th cols of b^T (jth row of b)
                out->data[i * out->cols +  j] +=
                    a->data[i * a ->cols + k]  *
                    b->data[j * b ->cols + k];
            }
        }
    }
}
static void _mat_mul_tn(matrix* out , const matrix* a , const matrix* b){
    for (u64 k = 0 ; k < a->rows; ++k){
     for(u64 i = 0 ; i < out->rows ; ++i){
        for (u64 j = 0 ; j < out->cols ; ++j ){
                // ith row of a^T (i th col of a )with j th cols of b
                out->data[i * out->cols +  j] +=
                    a->data[k * a ->cols + i]  *
                    b->data[k * b ->cols + j];
            }
        }
    }
}
static void _mat_mul_tt(matrix* out , const matrix* a , const matrix* b){
     for(u64 i = 0 ; i < out->rows ; ++i){
        for (u64 k = 0 ; k < a->cols; ++k){
        for (u64 j = 0 ; j < out->cols ; ++j ){
                // ith row of a with j th cols of b
                out->data[i * out->cols +  j] +=
                    a->data[k * a ->cols + i]  *
                    b->data[i * b ->cols + k];
            }
        }
    }
}

b32 mat_mul(matrix* out , const matrix* a , const matrix* b,
            b8 zero_out , b8 transpose_a , b8 transpose_b){

    u64 a_rows = transpose_a ? a->cols : a->rows;
    u64 a_cols = transpose_a ? a->rows : a -> cols;

    u64 b_rows = transpose_b ? b->cols : b->rows;
    u64 b_cols = transpose_b ? b->rows : b -> cols;

    if(a_cols != b_rows) return false;

    if(out-> rows != a_rows || out->cols != b_cols) return false;

    if(zero_out) mat_clear(out);

    u32  transpose = (transpose_a << 1) | transpose_b ;

    switch(transpose){
        case 0b00: _mat_mul_nn(out , a , b) ; break;
        case 0b01: _mat_mul_nt(out , a , b) ; break;
        case 0b10: _mat_mul_tn(out , a , b) ; break;
        case 0b11: _mat_mul_tt(out , a , b) ; break;
    }


    return true;
}
