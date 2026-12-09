# Creeploy: Secure DNN Deployment on Heterogeneous SoCs

Creeploy extends [Deeploy](https://github.com/pulp-platform/Deeploy), an ONNX-to-C compiler for heterogeneous Systems-on-Chip (SoCs), to support secure Deep Neural Network (DNN) deployment on the **Astral platform** through the integration of **OpenTitan**.

The project extends the original Deeploy compilation flow by introducing OpenTitan-managed DMA transfers and runtime cryptographic operations, enabling data confidentiality across secure and non-secure memory domains during neural network execution.

## Main Features

- **OpenTitan DMA offloading:** generation of neural network code that relies on the OpenTitan DMA engine instead of the internal PULP cluster DMA (Mchan) for selected memory transfers.
- **Secure DMA transfers:** optional encryption and decryption of data transferred between secure and non-secure memory regions.
- **Runtime cryptographic operations:** cryptographic processing is delegated to OpenTitan and performed during neural network execution.
- **Compiler and firmware integration:** a modified Deeploy compilation flow supported by dedicated OpenTitan runtime firmware.
- **Astral platform support:** integration of secure data movement into the heterogeneous computing architecture of Astral.

## Architecture and Implementation

Creeploy consists of two main components: a modified version of the Deeploy compiler and dedicated firmware running on OpenTitan.

### 1. Deeploy Compiler Extensions

In the original PULP-based deployment flow, the cluster DMA controller (Mchan) handles memory transfers required during neural network execution.

Creeploy extends the code generation process to redirect selected DMA operations to the OpenTitan DMA engine. The generated C code contains the corresponding runtime calls required to offload data movement to OpenTitan.

This allows memory transfers associated with neural network execution to be managed by OpenTitan while computational kernels continue to execute on the PULP cluster.

### 2. Secure Data Transfers

In addition to conventional DMA transfers, Creeploy introduces support for secure data movement.

Each transfer offloaded to OpenTitan can optionally involve cryptographic processing, depending on the security requirements of the transferred data.

For secure transfers:

- **Secure to non-secure memory:** data is encrypted before being written to non-secure memory.
- **Non-secure to secure memory:** encrypted data is decrypted before being made available in secure memory.

Encryption and decryption are performed at runtime by OpenTitan rather than by the computational kernels running on the PULP cluster.

This mechanism allows sensitive neural network data to be stored in encrypted form in non-secure memory and recovered in plaintext within the secure memory domain when required for computation.

Both conventional and secure DMA transfers are supported, allowing cryptographic processing to be applied selectively.

### 3. OpenTitan Runtime Firmware

The repository includes a dedicated [OpenTitan fork](https://github.com/smartsystem-edagroup/opentitan) as a Git submodule.

Within this submodule, the `aes_trash_test` directory contains the firmware implementation required to support the runtime functionalities introduced in Creeploy.

The firmware is responsible for:

- Handling DMA requests issued by the generated neural network code.
- Managing data transfers through the OpenTitan DMA engine.
- Performing encryption and decryption for secure transfers.
- Providing the runtime support required by the modified Deeploy compilation flow.

The firmware must be compiled and executed on OpenTitan to enable the OpenTitan-based DMA functionalities during neural network execution.

Despite its name, `aes_trash_test` provides the firmware-side implementation supporting the secure deployment flow.

## Deployment Flow

The overall deployment flow consists of the following steps:

1. An ONNX neural network is provided to Creeploy.
2. The compiler generates optimized C code for the target platform.
3. Selected DMA operations are mapped to OpenTitan instead of Mchan.
4. The generated network is compiled for the target computing platform.
5. The OpenTitan runtime firmware is compiled and executed on OpenTitan.
6. During inference, the PULP cluster executes the computational kernels, while OpenTitan handles the offloaded DMA requests and performs cryptographic operations when required.

The compiler and the OpenTitan firmware operate together to provide secure data movement during neural network execution.

## Repository Structure

| Directory | Description |
|---|---|
| `Deeploy/` | Compiler implementation, including the code generation extensions. |
| `DeeployTest/` | Neural network tests and deployment runners. |
| `TargetLibraries/` | Target-specific computational kernels and runtime libraries. |
| `opentitan/` | OpenTitan Git submodule containing the runtime firmware. |
| `docs/` | Compiler documentation. |
| `toolchain/` | Target-specific toolchain configuration. |
| `scripts/` | Auxiliary scripts. |

## Getting Started

### Clone the Repository

Clone Creeploy and initialize its Git submodules:

```bash
git clone --recursive https://github.com/smartsystem-edagroup/Creeploy.git
cd Creeploy
```

If the repository has already been cloned, initialize and update the submodules with:

```bash
git submodule update --init --recursive
```

The OpenTitan submodule is required to build the firmware supporting the extended DMA functionalities.

### Install Creeploy

Install the modified Deeploy compiler in editable mode:

```bash
pip install -e .
```

The target-specific toolchains and simulation environments are also required to compile and execute the generated code.

Refer to the original [Deeploy documentation](https://pulp-platform.github.io/Deeploy/) for instructions on setting up the compiler environment.

### Neural Network Code Generation

For this project, neural network source files (`.c` and `.h`) must be generated using the following Deeploy runner:

```bash
deeployRunner_tiled_siracusa.py
```

This runner has been adapted to generate neural network code targeting a standalone PULP cluster operating without a Fabric Controller (FC).

In addition, it integrates the custom DMA calls introduced in Creeploy, enabling memory transfers to be offloaded to the OpenTitan DMA engine instead of the internal PULP cluster DMA (Mchan). These custom calls also support secure data transfers, allowing OpenTitan to perform encryption and decryption at runtime when required.

Using this specific runner ensures that the generated neural network code is compatible with both the target hardware architecture and the dedicated OpenTitan runtime firmware provided within this repository.

### Build the OpenTitan Firmware

Navigate to the `aes_trash_test` directory within the OpenTitan submodule:

```bash
cd opentitan/sw/tests/carfield/aes_trash_test
```

Build the firmware by running:

```bash
make clean all
```

The resulting firmware provides the runtime support required to handle ML task offloading, custom DMA requests, and secure data transfers, including runtime encryption and decryption.

Once compiled, the firmware must be loaded into OpenTitan SRAM and executed before deploying and running a neural network generated with Creeploy.

### Generate and Execute a Neural Network

Use the Deeploy deployment flow for the target platform to generate and compile the neural network.

The generated network code and the OpenTitan firmware must be deployed together to enable OpenTitan-managed DMA transfers and runtime encryption and decryption.

<img width="1448" height="1086" alt="image" src="https://github.com/user-attachments/assets/37800e77-ded1-470f-ac2e-d09375d72624" />


## Documentation

- [Original Deeploy repository](https://github.com/pulp-platform/Deeploy)
- [Deeploy documentation](https://pulp-platform.github.io/Deeploy/)
- [OpenTitan project](https://github.com/lowRISC/opentitan)
- [OpenTitan documentation](https://opentitan.org/book/)
- [Creeploy OpenTitan fork](https://github.com/smartsystem-edagroup/opentitan)

## Acknowledgements

Creeploy builds upon Deeploy, developed within the PULP project, a joint effort between ETH Zurich and the University of Bologna, and OpenTitan, an open-source silicon Root of Trust project.

## Publications

For research based on the original Deeploy compiler, please refer to the following publications:

- [Deeploy: Enabling Energy-Efficient Deployment of Small Language Models on Heterogeneous Microcontrollers](https://doi.org/10.1109/TCAD.2024.3443718)
- [Toward Attention-based TinyML: A Heterogeneous Accelerated Architecture and Automated Deployment Flow](https://doi.org/10.1109/MDAT.2025.3527371)

## License

Refer to the `LICENSES/` directory and the individual source file headers for licensing information. External submodules retain their respective licenses.
