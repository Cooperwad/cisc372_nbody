.RECIPEPREFIX = >
FLAGS= -DDEBUG
LIBS= -lm
CC=gcc
NVCC=nvcc
ALWAYS_REBUILD=makefile

nbody: nbody.o compute.o compute_cuda.o
>$(NVCC) $(FLAGS) $^ -o $@ $(LIBS)

nbody.o: nbody.c planets.h config.h vector.h compute.h $(ALWAYS_REBUILD)
>$(CC) $(FLAGS) -c $<

compute.o: compute.c config.h vector.h compute_cuda.h $(ALWAYS_REBUILD)
>$(CC) $(FLAGS) -c $<

compute_cuda.o: compute_cuda.cu config.h vector.h compute_cuda.h $(ALWAYS_REBUILD)
>$(NVCC) $(FLAGS) -c $<

clean:
>rm -f *.o nbody