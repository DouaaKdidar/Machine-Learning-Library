#include<string.h>

#include "model.h"
#include "nn_ops.h"


model_var* mv_create(
    mem_arena* arena , model_context* model , u32 rows , u32 cols , u32 flags
){
    model_var* out = PUSH_STRUCT(arena  , model_var);

    out-> index = model->num_vars++;
    out-> flags = flags;
    out-> op = MV_OP_CREATE;
    out-> val = mat_create(arena ,rows , cols);

    if(flags & MV_FLAG_REQUIRES_GRAD){
        out-> grad = mat_create(arena , rows , cols);
    }

    if(flags && MV_FLAG_INPUT) model-> input = out ;
    if(flags && MV_FLAG_OUTPUT) model-> output = out ;
    if(flags && MV_FLAG_DESIRED_OUTPUT) model-> desired_output = out ;
    if(flags && MV_FLAG_COST) model-> cost = out ;

    return out;
}

static model_var* _mv_unary_impl(
    mem_arena* arena , model_context* model ,
    model_var* input , u32 rows , u32 cols , u32 flags , model_var_op op
){
    if (input -> flags & MV_FLAG_REQUIRES_GRAD){
        flags |= MV_FLAG_REQUIRES_GRAD;
    }

    model_var* out = mv_create(arena , model , rows , cols , flags);
    out-> op = op;
    out-> inputs[0] = input;

    return out;
}
static model_var* _mv_binary_impl(
    mem_arena* arena , model_context* model ,
    model_var* a , model_var* b , u32 rows , u32 cols , u32 flags , model_var_op op
){
    if ((a  -> flags & MV_FLAG_REQUIRES_GRAD) ||  (b -> flags & MV_FLAG_REQUIRES_GRAD)){
        flags |= MV_FLAG_REQUIRES_GRAD;
    }

    model_var* out = mv_create(arena , model , rows , cols , flags);
    out->op = op;
    out->inputs[0] = a;
    out->inputs[1] = b;
    return out;
}

model_var* mv_relu(
  mem_arena* arena, model_context* model , model_var* input , u32 flags
){
   return _mv_unary_impl(arena , model , input ,
        input->val-> rows , input-> val ->rows , flags , MV_OP_RELU);
}

model_var* mv_softmax(
  mem_arena* arena, model_context* model , model_var* input , u32 flags
){
    return _mv_unary_impl(arena , model , input ,
        input->val-> rows , input-> val ->rows , flags , MV_OP_SOFTMAX);
}


model_var* mv_add(
  mem_arena* arena, model_context* model , model_var* a , model_var* b , u32 flags
){
    if(a -> val -> rows != b-> val-> rows  || a -> val -> cols != b-> val-> cols ) return NULL;
    return _mv_binary_impl(arena , model , a , b , a->val->rows , b->val->cols , flags , MV_OP_ADD );
}

model_var* mv_sub(
  mem_arena* arena, model_context* model , model_var* a , model_var* b , u32 flags
){
     if(a -> val -> rows != b-> val-> rows  || a -> val -> cols != b-> val-> cols ) return NULL;
    return _mv_binary_impl(arena , model , a , b , a->val->rows , b->val->cols , flags , MV_OP_SUB );
}

model_var* mv_mul(
  mem_arena* arena, model_context* model , model_var* a , model_var* b , u32 flags
){
    if(a -> val -> cols != b-> val-> rows) return NULL;
    return _mv_binary_impl(arena , model , a , b , a->val->rows , b->val->cols , flags , MV_OP_MATMUL );
}
model_var* mv_cross_entropy(
  mem_arena* arena, model_context* model , model_var* p , model_var* q , u32 flags
){
    if(p -> val -> rows != q-> val-> rows  || p -> val -> cols != q-> val-> cols ) return NULL;
    return _mv_binary_impl(arena , model , p , q , p->val->rows , q->val->cols , flags , MV_OP_CROSS_ENTROPY );
}

model_program model_prog_create(mem_arena* arena, model_context* context , model_var* out_var){
    mem_arena_temp scratch = arena_scratch_get(&arena , 1);
    //keep track of what we have visited
    b8* visited = PUSH_ARRAY(scratch.arena, b8 , model-> num_vars);

    u32 stack_size = 0;
    u32 out_size;
    model_var** stack = PUSH_ARRAY(scratch.arena , model_var* , model-> num_vars);
    model_var** out = PUSH_ARRAY(scratch.arena , model_var* , model-> num_vars);

    stack[stack_size++ ] = out_var;

    while (stack_size > 0) {
        model_var* cur = stack[--stack_size];
        if (cur -> index >= model->num_vars) {continue;}

        if (visited[cur->index]){
            out[out_size++] = cur;
            continue;
        }
        visited[cur->index] = true;
        stack[stack_size++] = cur;

        u32 num_inputs = MV_NUM_INPUTS(cur->op);
        for(u32 i = 0; i <num_inputs ; i++){
            model_var* input = cur->inputs[i];

            if(input -> index >= model -> num_vars || visited[input -> index]) continue;
            for(u32 j = 0 ; j < stack_size ; j++){
                if(stack[j] == input ){
                    for (u32 k = j ; k < stack_size -1 ; k++){
                        stack[k] = stack[k+1];
                    }
                    stack_size--;
                }
            }
            stack[stack_size++] = input;
        }
    }
    model_program prog = {
        .size = out_size,
        .vars = PUSH_ARRAY_NZ(arena , model_var* , out_size)
    };
    memcpy(prog.vars , out , sizeof(model_var*)  *  out_size);
    arena_scratch_release(scratch);
}

void model_prog_compute(model_program* prog){
    for(u32 i = 0 ; i < prog->size ; i++){
        model_var* cur = prog->vars[i];

        model_var* a = cur-> inputs[0];
        model_var* b = cur-> inputs[1];

        switch (cur -> op)
        {
        case MV_OP_NULL:
        case MV_OP_CREATE : break;

        case _MV_OP_UNARY_START : break ;
        case MV_OP_RELU : {mat_relu(cur->val , a->val);};
        case MV_OP_SOFTMAX : {mat_softmax(cur->val  , a -> val ); };
        case MV_OP_MATMUL: {
            mat_mul(cur-> val , a -> val , b -> val , 1 , 0 , 0);
        } break ;
        case MV_OP_CROSS_ENTROPY: {
            mat_cross_entropy(cur -> val , a -> val , b -> val);
        }break ;


        }
    }
}

// TODO: model_prog_compute_grads, model_create, model_compile,
//       model_feedforward, model_train
