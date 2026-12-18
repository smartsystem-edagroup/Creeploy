# SPDX-FileCopyrightText: 2023 ETH Zurich and University of Bologna
#
# SPDX-License-Identifier: Apache-2.0

import argparse
import hashlib
import os
import sys
from collections import OrderedDict
from typing import List, Tuple

import numpy as np
import onnx
import onnx_graphsurgeon as gs
import pytest
from testUtils.codeGenerate import generateTestNetwork
from testUtils.graphDebug import generateDebugConfig
from testUtils.platformMapping import mapDeployer, mapPlatform, setupMemoryPlatform
from testUtils.testRunner import TestGeneratorArgumentParser
from testUtils.tilingUtils import DBOnlyL3Tiler, DBTiler, SBTiler
from testUtils.typeMapping import inferTypeAndOffset

from Deeploy.DeeployTypes import CodeGenVerbosity, NetworkDeployer, ONNXLayer
from Deeploy.EngineExtension.NetworkDeployers.EngineColoringDeployer import EngineColoringDeployerWrapper
from Deeploy.Logging import DEFAULT_LOGGER as log
from Deeploy.MemoryLevelExtension.MemoryLevels import MemoryHierarchy, MemoryLevel
from Deeploy.MemoryLevelExtension.NetworkDeployers.MemoryLevelDeployer import MemoryDeployerWrapper
from Deeploy.MemoryLevelExtension.OptimizationPasses.MemoryLevelAnnotationPasses import AnnotateDefaultMemoryLevel, \
    AnnotateIOMemoryLevel
from Deeploy.Targets.Neureka.OptimizationPasses.MemoryLevelAnnotationPasses import AnnotateNeurekaWeightMemoryLevel
from Deeploy.Targets.PULPOpen.Platform import PULPClusterEngine
from Deeploy.TilingExtension.TilerExtension import TilerDeployerWrapper


# Mock of the Global Scheduler's inteface
# Returns a list of list of nodes instead of simply a list
# Inner list represent the patter over which we tile
def _mockScheduler(graph: gs.Graph) -> List[List[gs.Node]]:

    schedule = [[node] for node in graph.nodes]

    return schedule


def _filterSchedule(schedule: List[List[gs.Node]], layerBinding: 'OrderedDict[str, ONNXLayer]') -> List[List[gs.Node]]:

    filteredSchedule = []

    for pattern in schedule:

        filteredSchedulePattern = []
        for node in pattern:
            if node.name in layerBinding.keys():
                filteredSchedulePattern.append(node)
        filteredSchedule.append(filteredSchedulePattern)

    return filteredSchedule


def setupDeployer(graph: gs.Graph, memoryHierarchy: MemoryHierarchy, defaultTargetMemoryLevel: MemoryLevel,
                  defaultIoMemoryLevel: MemoryLevel, verbose: CodeGenVerbosity,
                  args: argparse.Namespace) -> Tuple[NetworkDeployer, bool]:

    inputTypes = {}
    inputOffsets = {}

    _DEEPLOYSTATEDIR = os.path.join(args.dumpdir, "deeployStates")

    inputs = np.load(f'{args.dir}/inputs.npz')
    tensors = graph.tensors()

    # Load as int64 and infer types later
    test_inputs = [inputs[x].reshape(-1).astype(np.float64) for x in inputs.files]

    platform, signProp = mapPlatform(args.platform)

    if args.enable_3x3:
        platform.engines[0].enable3x3 = True
    if args.enableStrides:
        platform.engines[0].enableStrides = True

    clusters = [engine for engine in platform.engines if isinstance(engine, PULPClusterEngine)]
    for cluster in clusters:
        cluster.n_cores = args.cores

    for index, num in enumerate(test_inputs):
        _type, offset = inferTypeAndOffset(num, signProp)
        inputTypes[f"input_{index}"] = _type
        inputOffsets[f"input_{index}"] = offset

    deployer = mapDeployer(platform,
                           graph,
                           inputTypes,
                           deeployStateDir = _DEEPLOYSTATEDIR,
                           inputOffsets = inputOffsets,
                           scheduler = _mockScheduler)
    deployer.encrypt = args.encrypt
    deployer.activationsInL1 = args.activations_l1

    # Make the deployer engine-color-aware
    if args.platform == "Siracusa_w_neureka":
        deployer = EngineColoringDeployerWrapper(deployer)

    # Make platform memory-aware after mapDeployer because it requires the platform to be an instance of an unwrapped platform
    deployer.Platform = setupMemoryPlatform(deployer.Platform, memoryHierarchy, defaultTargetMemoryLevel)

    memoryLevelAnnotationPasses = [
        AnnotateIOMemoryLevel(defaultIoMemoryLevel.name),
        AnnotateDefaultMemoryLevel(memoryHierarchy)
    ]

    if args.neureka_wmem:
        weightMemoryLevel = memoryHierarchy.memoryLevels["WeightMemory_SRAM"]
        memoryLevelAnnotationPasses.append(
            AnnotateNeurekaWeightMemoryLevel(neurekaEngineName = deployer.Platform.engines[0].name,
                                             weightMemoryLevel = weightMemoryLevel))

    # Make the deployer memory-level aware
    deployer = MemoryDeployerWrapper(deployer, memoryLevelAnnotationPasses)

    # Make the deployer tiler aware
    # VJUNG: Create unique ID for the IO files of minimalloc and prevent conflict in case of parallel execution
    unique_params = f"{args.dumpdir}_L1{args.l1}_L2{args.l2}_{args.defaultMemLevel}_DB{args.doublebuffer}"
    testIdentifier = hashlib.md5(unique_params.encode()).hexdigest()[:16]

    if args.doublebuffer:
        assert args.defaultMemLevel in ["L3", "L2"]
        if args.defaultMemLevel == "L3":
            deployer = TilerDeployerWrapper(deployer, DBOnlyL3Tiler, testName = testIdentifier, workDir = args.dumpdir)
        else:
            deployer = TilerDeployerWrapper(deployer, DBTiler, testName = testIdentifier, workDir = args.dumpdir)
    else:
        deployer = TilerDeployerWrapper(deployer, SBTiler, testName = testIdentifier, workDir = args.dumpdir)

    deployer.tiler.visualizeMemoryAlloc = args.plotMemAlloc
    deployer.tiler.memoryAllocStrategy = args.memAllocStrategy
    deployer.tiler.searchStrategy = args.searchStrategy

    return deployer, signProp


if __name__ == '__main__':

    parser = TestGeneratorArgumentParser(
        description = "Deeploy Code Generation Utility with Memory Level Annotation and Tiling Extension.")

    parser.add_argument('--debug',
                        dest = 'debug',
                        action = 'store_true',
                        default = False,
                        help = 'Enable debugging mode\n')
    parser.add_argument('--defaultMemLevel',
                        metavar = 'defaultMemLevel',
                        dest = 'defaultMemLevel',
                        type = str,
                        default = "L2",
                        help = 'Set default memory level\n')
    parser.add_argument('--neureka-wmem',
                        dest = "neureka_wmem",
                        action = "store_true",
                        default = False,
                        help = 'Adds weight memory and neureka engine color\n')
    parser.add_argument('--enable-3x3',
                        dest = "enable_3x3",
                        action = "store_true",
                        default = False,
                        help = 'Adds EXPERIMENTAL support for 3x3 convolutions on N-EUREKA\n')
    parser.add_argument('--enableStrides',
                        dest = "enableStrides",
                        action = "store_true",
                        default = False,
                        help = 'Adds EXPERIMENTAL support for strided convolutions on N-EUREKA\n')
    parser.add_argument('--doublebuffer', action = 'store_true')
    parser.add_argument('--l1',
                        metavar = 'l1',
                        dest = 'l1',
                        type = int,
                        default = 64000,
                        help = 'Set L1 size in bytes. \n')
    parser.add_argument('--l2',
                        metavar = 'l2',
                        dest = 'l2',
                        type = int,
                        default = 1024000,
                        help = 'Set L2 size in bytes.\n')
    parser.add_argument('--activations-l1',
                        dest = 'activations_l1',
                        action = 'store_true',
                        default = False,
                        help = 'Keep the intermediate activations in an L1 cache, never in L2 (needs -e); input and output stay in L2. The tiling budget '
                        'becomes min(--l1, --l1-total - cache).\n')
    parser.add_argument('--l1-total',
                        metavar = 'l1_total',
                        dest = 'l1_total',
                        type = int,
                        default = 81408,
                        help = 'L1 bytes available to the network with --activations-l1 (tiling arena + activation '
                        'cache). Default for pulp_cluster_runtime: 96 KiB of L1 data - 16 KiB of cluster stacks - '
                        '256 B of static L1 data (tables, descriptor) - 256 B of margin.\n')
    parser.add_argument('--shouldFail', action = 'store_true')
    parser.add_argument('--memAllocStrategy',
                        metavar = 'memAllocStrategy',
                        dest = 'memAllocStrategy',
                        type = str,
                        default = "MiniMalloc",
                        help = """Choose the memory allocation strategy, possible values are:
                            - TetrisRandom: Randomly sample an placement schedule (order) for the Tetris Memory Allocation.
                            - TetrisCo-Opt: Co-optimize the placement schedule with the tiling solver (works best with random-max solver strategy).
                            - MiniMalloc: Use SotA static memory allocator from https://dl.acm.org/doi/10.1145/3623278.3624752
                        """)
    parser.add_argument('--searchStrategy',
                        metavar = 'searchStrategy',
                        dest = 'searchStrategy',
                        type = str,
                        default = "random-max",
                        help = """Choose the search strategy for the CP solver:
                            - random-max: Initalize the permutation matrix variables randomly and initalize all other variables at their maximal value. This is recommended and lead to better solutions.
                            - max: Initalize all variables at their maximal value.
                            - min: Initalize all variables at their minimal value.
                        """)
    parser.add_argument('--profileTiling', action = "store_true")
    parser.add_argument('--plotMemAlloc',
                        action = 'store_true',
                        help = 'Turn on plotting of the memory allocation and save it in the deeployState folder\n')
    parser.add_argument(
        "--cores",
        type = int,
        default = 1,
        help =
        "Number of cores on which the network is run. Currently, required for im2col buffer sizing on Siracusa. Default: 1."
    )

    parser.set_defaults(shouldFail = False)
    args = parser.parse_args()

    log.debug("Arguments: %s", args)

    verbosityCfg = CodeGenVerbosity(None)

    if args.profileTiling:
        verbosityCfg.tilingProfiling = True

    onnx_graph = onnx.load_model(f'{args.dir}/network.onnx')
    graph = gs.import_onnx(onnx_graph)

    inputTypes = {}
    inputOffsets = {}

    inputs = np.load(f'{args.dir}/inputs.npz')
    outputs = np.load(f'{args.dir}/outputs.npz')
    if os.path.isfile(f'{args.dir}/activations.npz'):
        activations = np.load(f'{args.dir}/activations.npz')
    else:
        activations = None

    tensors = graph.tensors()

    if args.debug:
        test_inputs, test_outputs, graph = generateDebugConfig(inputs, outputs, activations, graph)
    else:
        # Load as int64 and infer types later
        test_inputs = [inputs[x].reshape(-1).astype(np.float64) for x in inputs.files]
        test_outputs = [outputs[x].reshape(-1).astype(np.float64) for x in outputs.files]

        # WIESEP: Hack to get CI running because only one specific array is used
        if "WaveFormer" in args.dir:
            test_inputs = [test_inputs[0]]
            test_outputs = [test_outputs[-2]]

    if args.activations_l1:
        if not args.encrypt:
            parser.error("--activations-l1 needs the CryptONNX pipeline (-e)")
        if args.defaultMemLevel != "L2":
            parser.error("--activations-l1 needs --defaultMemLevel=L2 (the activation cache replaces the L2 arena)")

    def makeDeployer(graph: gs.Graph, l1Size: int) -> Tuple[NetworkDeployer, bool]:
        # Instantiate Classes Requried for Memory Level Annotation Extension
        L3 = MemoryLevel(name = "L3", neighbourNames = ["L2"], size = 64000000)
        L2 = MemoryLevel(name = "L2", neighbourNames = ["L3", "L1"], size = args.l2)
        L1 = MemoryLevel(name = "L1", neighbourNames = ["L2"], size = l1Size)
        memoryLevels = [L3, L2, L1]

        if args.neureka_wmem:
            memoryLevels.append(MemoryLevel(name = "WeightMemory_SRAM", neighbourNames = [], size = 4 * 1024 * 1024))

        memoryHierarchy = MemoryHierarchy(memoryLevels)
        memoryHierarchy.setDefaultMemoryLevel(args.defaultMemLevel)

        return setupDeployer(graph,
                             memoryHierarchy,
                             defaultTargetMemoryLevel = L1,
                             defaultIoMemoryLevel = memoryHierarchy.memoryLevels[args.defaultMemLevel],
                             verbose = verbosityCfg,
                             args = args)

    deployer, signProp = makeDeployer(graph, args.l1)

    platform = deployer.Platform

    log.debug(f"Platform: {platform} (sign: {signProp})")

    log.debug("Platform Engines:")
    for engine in platform.engines:
        log.debug(f" - {engine.name}: {engine}")

    log.debug(f"Deployer: {deployer}")

    for index, num in enumerate(test_inputs):
        _type, offset = inferTypeAndOffset(num, signProp)
        inputTypes[f"input_{index}"] = _type
        inputOffsets[f"input_{index}"] = offset

    schedule = _filterSchedule(_mockScheduler(graph), deployer.layerBinding)

    if args.shouldFail:
        with pytest.raises(Exception):
            _ = deployer.generateFunction(verbosityCfg)

        print("\033[92mCode Generation test ended, failed as expected!\033[0m")
        sys.exit(0)
    else:

        _ = deployer.prepare(verbosityCfg)

        if args.activations_l1:
            from Deeploy.ActivationsL1 import CACHE_ARENA, TILING_ARENA, arenaBytes, checkActivationsInL1, \
                checkBudget, relocateActivationCache

            # Tiling budget = min(--l1, --l1-total - cache). The cache (activation arena) does not depend on the
            # tiling: if it does not fit next to the tiling arena, the network is tiled again with a smaller budget.
            tiling, cache = arenaBytes(deployer.ctxt, TILING_ARENA), arenaBytes(deployer.ctxt, CACHE_ARENA)
            log.info(f"Activations in L1: tiling arena {tiling} B, activation cache {cache} B, "
                     f"budget {args.l1_total} B")
            if tiling + cache > args.l1_total:
                l1Size = args.l1_total - cache
                if l1Size <= 0:
                    raise RuntimeError(f"Activations in L1: the activation cache alone ({cache} B) exceeds the L1 "
                                       f"budget of {args.l1_total} B (--l1-total)")
                log.info(f"Activations in L1: tiling again with an L1 budget of {l1Size} B instead of {args.l1}")
                # Fresh model from disk: the first deployment modifies the loaded one (CryptONNX)
                graph = gs.import_onnx(onnx.load_model(f'{args.dir}/network.onnx'))
                if args.debug:
                    _, _, graph = generateDebugConfig(inputs, outputs, activations, graph)
                deployer, signProp = makeDeployer(graph, l1Size)
                _ = deployer.prepare(verbosityCfg)
                if arenaBytes(deployer.ctxt, CACHE_ARENA) != cache:
                    raise RuntimeError("Activations in L1: the activation cache changed with the tiling budget")
                tiling = arenaBytes(deployer.ctxt, TILING_ARENA)
                log.info(f"Activations in L1: tiling arena {tiling} B, activation cache {cache} B")

            checkBudget(deployer.ctxt, args.l1_total)
            checkActivationsInL1(deployer.ctxt)
            relocateActivationCache(deployer.ctxt)

        # Offset the input and output values if signprop
        if signProp:
            test_inputs = [value - inputOffsets[f"input_{i}"] for i, value in enumerate(test_inputs)]

            for i, values in enumerate(test_outputs):
                buffer = deployer.ctxt.lookup(f"output_{i}")
                if buffer._type.referencedType.typeName == "float32_t":
                    continue
                if not buffer._signed:
                    values -= buffer.nLevels // 2

        generateTestNetwork(deployer, test_inputs, test_outputs, args.dumpdir, verbosityCfg)
