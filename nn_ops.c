#include<math.h>

#include "nn_ops.h"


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

// TODO: mat_relu_add_grad, mat_softmax_add_gard, mat_cross_entropy_add_grad
