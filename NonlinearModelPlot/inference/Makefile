MAKER = nvcc
CFLAGS = -lm -lgsl -lgslcblas -lcublas -lcurand -lcudnn

run: main.cu analytical.o dense.o
	$(MAKER) $(CFLAGS) main.cu analytical.o dense.o -o run

analytical.o: analytical.cu
	$(MAKER) $(CFLAGS) -c analytical.cu

dense.o: dense.cu
	$(MAKER) $(CFLAGS) -c dense.cu

clean:
	rm -f *.o *.csv *.tmp *.svg run
