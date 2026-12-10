ARG BUILD_FROM
FROM ${BUILD_FROM} AS build

RUN apk add --no-cache build-base cmake git curl libstdc++ linux-headers

WORKDIR /src
RUN git clone --depth 1 https://github.com/ggml-org/llama.cpp.git
RUN cmake -S llama.cpp -B llama.cpp/build \
      -DCMAKE_BUILD_TYPE=Release \
      -DLLAMA_CURL=OFF \
      -DGGML_NATIVE=OFF \
      -DGGML_OPENMP=ON \
 && cmake --build llama.cpp/build --target llama-server -j"$(nproc)"

FROM ${BUILD_FROM}

RUN apk add --no-cache libstdc++ libgomp curl

COPY --from=build /src/llama.cpp/build/bin/llama-server /usr/bin/llama-server
COPY run.sh /run.sh
RUN chmod a+x /run.sh

WORKDIR /data
CMD [ "/run.sh" ]
