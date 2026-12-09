MAKER = nvcc
CFLAGS = -O3 -std=c++14 -arch=sm_70 -Xcompiler -fopenmp
LIBS = -lm -lgomp -lgsl -lgslcblas -lcublas -lcurand -lcudnn

run: main.o analytical.o dense.o ga.o
	$(MAKER) $(CFLAGS) main.o analytical.o dense.o ga.o $(LIBS) -o run

main.o: main.cu basic.h analytical.h dense.h ga.h
	$(MAKER) $(CFLAGS) -c main.cu

analytical.o: analytical.cu basic.h analytical.h
	$(MAKER) $(CFLAGS) -c analytical.cu

ga.o: ga.cu basic.h ga.h
	$(MAKER) $(CFLAGS) -c ga.cu

dense.o: dense.cu basic.h dense.h analytical.h ga.h
	$(MAKER) $(CFLAGS) -c dense.cu

clean:
	rm -f *.o *.csv *.tmp *.svg run
