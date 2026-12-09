MAKER = nvcc
CFLAGS = -lm -lgsl -lgslcblas -lcublas -lcurand -lcudnn

run: main.cu analytical.o matrix.o dense.o
	$(MAKER) $(CFLAGS) main.cu analytical.o matrix.o dense.o -o run

analytical.o: analytical.cu
	$(MAKER) $(CFLAGS) -c analytical.cu

matrix.o: matrix.cu
	$(MAKER) $(CFLAGS) -c matrix.cu

dense.o: dense.cu
	$(MAKER) $(CFLAGS) -c dense.cu

clean:
	rm -f *.o *.csv *.tmp *.svg run
