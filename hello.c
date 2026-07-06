#include<stdio.h>
#include<stdlib.h>
#include<time.h>
//#include "rand.h"


float train[][2] = {
    {0, 0}, 
    {1, 2}, 
    {2, 4}, 
    {3, 6}, 
    {4 ,8}
}; 


#define train_count (sizeof(train)/sizeof(train[0]))


float rand_float(void){
    return (float) rand() / (float) RAND_MAX; 
}

float loss(float w , float b){

    float  mse = 0.0f; 
    for(size_t i = 0 ; i < train_count; ++i){
        float x = train[i][0];
        float y = x*w + b; 
        float d  = (y - train[i][1]); 
        mse += d*d;  
    }
    mse /= train_count; 
    return mse; 
}

int main(){
    //srand(time(0)); 
    srand(69); 
    float w = rand_float()*10.0f; 
    float b = rand_float()*5.0f;  

    float eps = 1e-3; 
    float rate = 1e-3; 

    
    for(size_t i = 0; i < 2000;  ++i){
        float dw = (loss(w + eps , b) - loss(w,b))/eps;
        float db = (loss(w , b + eps) - loss(w,b))/eps;

        w -= rate* dw; 
        b -= rate* db;  
        printf("loss = %f\n , w = %f\n , b = %f\n", loss(w , b) , w  , b);   
    }

}