FROM quay.io/fenicsproject/stable:latest
USER root

# install the basic dependencies
RUN apt-get update \
    && apt-get install --no-install-recommends --yes \
    libglu1 \
    libxcursor-dev \
    libxft-dev \
    libxinerama-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

RUN pip3 install cython==0.29.4
# install h5py
RUN git clone --single-branch --depth 1 --branch 2.9.0 https://github.com/h5py/h5py.git \
&& cd h5py \
&& python3 setup.py configure --mpi \
&& python3 setup.py install \
&& cd .. \
&& sudo rm -rvf h5py

# install gmsh
RUN wget gmsh.info/bin/Linux/gmsh-4.1.5-Linux64.tgz \
&& tar -xzf gmsh-4.1.5-Linux64.tgz  \
&& rm -f gmsh-4.1.5-Linux64.tgz

COPY requirements.txt /tmp/requirements.txt
RUN pip3 install -r /tmp/requirements.txt

USER fenics
WORKDIR $FENICS_HOME

# PYTHONPATH must point to the project root (parent of the NSAC/ package), not inside it
RUN echo "export PYTHONPATH=${FENICS_HOME}/shared:${PYTHONPATH}" >> $FENICS_HOME/fenics.env.conf
RUN echo "export PATH=$FENICS_HOME/gmsh-4.1.5-Linux64/bin:$PATH" >> ~/.bashrc


USER root

# start interactive shell
CMD ["/bin/bash","-i"]
