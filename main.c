#define _CRT_SECURE_NO_WARNINGS

#include<stdio.h>

#include "arena.h"
#include "lin_alg.h"
#include "model.h"

static void draw_mnist_digit(f32* data);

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
static void  draw_mnist_digit(f32* data){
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
