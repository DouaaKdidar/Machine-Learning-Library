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
void _mat_mul_nn(matrix* out , matrix* a , matrix* b){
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
void _mat_mul_nt(matrix* out , matrix* a , matrix* b){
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
void _mat_mul_tn(matrix* out , matrix* a , matrix* b){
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
void _mat_mul_tt(matrix* out , matrix* a , matrix* b){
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


b32 mat_relu(matrix* out , const matrix* in){
    if(!check_same_dim(out , in)) return false; 

    u64 size = in-> cols * in -> rows; 

    for(u64 i  = 0 ; i < size; ++i){
        (in->data)[i] *= MAX(0.f , in->data[i]) ; 
    }

    return true; 
} 


b32 mat_softmax(matrix* out , const matrix* in){
    // ou_i = e^ e^ a_i /sum(e^a_i); 
    if(!check_same_dim(out  , in)) return false; 

    u64 size = out-> cols * out -> rows; 

    f32 sum = 0.f; 

    for(u64 i = 0 ; i < size ; ++i){
        out->data[i] = expf(in->data[i]); 
        sum += out->data[i]; 
    }

    mat_scale(out , 1.0f / sum); 

    return true; 
    
}
//p expected (label , true value) , q is the output of the current model 
b32 mat_cross_entropy(matrix* out , const matrix* p , const matrix* q){
    if(!check_same_dim(p, q)) return false; 
    if(!check_same_dim(out , p )) return false; 


    u64 size = out-> cols * out -> rows;

   for(u64 i = 0 ; i < size ; ++i){
        out->data[i] = (p->data[i] == 0.0f)? 
                        p->data[i] : p->data[i] * -logf(q->data[i]); 
    }


    return true; 
}



b32 mat_relu_add_grad(matrix* out , const matrix* in); 
b32 mat_softmax_add_gard(matrix* out , const matrix* softmax_out); 
//p expected (label , true value) , q is the output of the current model 
b32 mat_cross_entropy_add_grad(matrix* out , const matrix* p , const matrix* q); 

int main(void){
    mem_arena* perm_arena = arena_create(GiB(1) , MiB(1)); 

    matrix* train_images = mat_load(perm_arena , 60000 , 784 , "train_images.mat"); 

    matrix* test_images = mat_load(perm_arena , 10000 , 784 , "test_images.mat"); 

    matrix* train_labels = mat_create(perm_arena, 60000  , 10); 

    matrix* test_labels = mat_create(perm_arena , 10000 , 10); 

    {
        matrix* train_labels_file = mat_load(perm_arena , 60000 ,  1 , "train_labels.mat"); 
        matrix* test_labels_file = mat_load(perm_arena, 10000 , 1 , "test_labels.mat" ); 

        for(u32 i = 1; i < 60000 ; i++){
            u32 num = train_labels_file->data[i]; 
            train_labels->data[i * 10 + num ] = 1.0f; 
        }
         
        for(u32 i = 1; i < 60000 ; i++){
            u32 num = test_labels_file->data[i]; 
            test_labels->data[i * 10 + num ] = 1.0f; 
        }
    }

    draw_mnist_digit(train_images->data); 

    for(u32 i = 0 ; i  < 20 ; i++){
        printf("%.0f" ,  train_labels->data[i]); 
    }
    printf("\n"); 
    
    arena_destroy(perm_arena); 

    return 0; 
}

//the mnist images are 28 by 28 pixels 
void  draw_mnist_digit(f32* data){
    for(u32 y = 0 ; y < 28  ; y++){
        for(u32 x = 0 ; x < 28 ; x++){
            f32 num = data[x + y * 28 ]; 
            u32 col = 232 + (u32)(num * 24); 
            printf("\x1b[48;5; %dm " , col); 
        }
        printf("\n"); 
    }
    printf("\x1b[0n"); 
}
