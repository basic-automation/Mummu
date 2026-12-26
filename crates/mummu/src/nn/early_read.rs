//! A readback that is queued on the device now and waited for later.
//!
//! A recorded decode step leaves its own pick as the next step's input, so
//! the next step needs nothing from the host. What kept the device idle
//! between two steps was the order: read the token, wait, submit. burn's own
//! readback cannot be split (its future queues the copy when it is first
//! polled, and that poll waits), so what is queued behind it waits too.
//! cubecl's queues the copy when it is called. [`EarlyRead`] holds the
//! buffer for that.

#[cfg(feature = "cuda")]
use burn::backend::Backend;
#[cfg(feature = "cuda")]
use burn::backend::{Cuda, backend_extension};
#[cfg(feature = "cuda")]
use burn::backend::tensor::IntTensor;
use burn::tensor::{Device, Int, Tensor};

#[cfg(feature = "cuda")]
type Client = cubecl_runtime::client::ComputeClient<cubecl::cuda::CudaRuntime>;
/// Where [`BufferOf::buffer_of`] leaves what it found.
#[cfg(feature = "cuda")]
pub type Found = std::sync::Arc<std::sync::Mutex<Option<cubecl_runtime::server::Handle>>>;

/// The buffer of a small `i32` tensor. While it lives the tensor is shared:
/// nothing may write it in place but what a recording has recorded already.
#[derive(Debug)]
pub struct EarlyRead {
    #[cfg(feature = "cuda")]
    buffer: cubecl_runtime::server::Handle,
}

/// The first value of the buffer as it was when [`EarlyRead::queue`] was
/// called. Waited for when dropped: the device writes to host memory it owns.
pub struct Queued {
    #[cfg(feature = "cuda")]
    read: Option<std::pin::Pin<Box<dyn Future<Output = Result<Vec<cubecl::bytes::Bytes>, cubecl_runtime::server::ServerError>> + Send>>>,
}

impl EarlyRead {
    /// `None`: `device` has no such reads.
    #[must_use]
    pub fn of(t: &Tensor<2, Int>, device: &Device) -> Option<Self> {
        #[cfg(feature = "cuda")]
        if crate::backend::cuda_client(device).is_some() && crate::backend::int_dtype(device) == burn::tensor::DType::I32.into() {
            let found = Found::default();
            drop(Tensor::<2, Int>::from_dispatch(<burn::backend::Dispatch as BufferOf>::buffer_of(t.clone().into_dispatch(), found.clone())));
            // The op may still be waiting in fusion's queue.
            let _ = Device::sync(device);
            let buffer = found.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take()?;
            return Some(Self { buffer });
        }
        let _ = (t, device);
        None
    }

    /// Queue the read behind everything submitted from this thread so far.
    #[must_use]
    pub fn queue(&self) -> Queued {
        #[cfg(feature = "cuda")]
        {
            static CLIENT: std::sync::OnceLock<Client> = std::sync::OnceLock::new();
            let client = CLIENT.get_or_init(|| {
                use cubecl::Runtime;
                cubecl::cuda::CudaRuntime::client(&cubecl::cuda::CudaDevice::new(0))
            });
            Queued { read: Some(Box::pin(client.read_async(vec![self.buffer.clone()]))) }
        }
        #[cfg(not(feature = "cuda"))]
        unreachable!("no device has such reads")
    }
}

impl Queued {
    /// # Errors
    /// The read, or something queued before it, failed on the device.
    pub fn wait(mut self) -> Result<i32, String> {
        self.first()
    }

    fn first(&mut self) -> Result<i32, String> {
        #[cfg(feature = "cuda")]
        if let Some(read) = self.read.take() {
            let bytes = cubecl::future::block_on(read).map_err(|e| format!("{e:?}"))?;
            let four = bytes.first().and_then(|b| b.get(..4)).and_then(|b| b.try_into().ok()).ok_or("an empty read")?;
            return Ok(i32::from_ne_bytes(four));
        }
        Err("already read".into())
    }
}

impl Drop for Queued {
    fn drop(&mut self) {
        #[cfg(feature = "cuda")]
        if self.read.is_some() {
            let _ = self.first();
        }
    }
}

#[cfg(feature = "cuda")]
#[backend_extension(Cuda: cfg(feature = "cuda"))]
/// See [`EarlyRead::of`].
pub trait BufferOf: Backend {
    /// `x`, and its buffer in `found`.
    fn buffer_of(x: IntTensor<Self>, found: Found) -> IntTensor<Self>;
}

#[cfg(feature = "cuda")]
impl<R: burn_cubecl::CubeRuntime> BufferOf for burn_cubecl::CubeBackend<R> {
    fn buffer_of(x: IntTensor<Self>, found: Found) -> IntTensor<Self> {
        *found.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(x.handle.clone());
        x
    }
}

#[cfg(all(feature = "fusion", feature = "cuda"))]
mod fusion_impl {
    use super::{BufferOf, Found};
    use burn::backend::tensor::IntTensor;
    use burn::tensor::DType;
    use burn_fusion::{
        Fusion, FusionBackend, FusionRuntime,
        stream::{Operation, StreamId},
    };
    use burn_ir::{CustomOpIr, HandleContainer, OperationIr, OperationOutput, TensorIr};

    #[derive(Clone, Debug)]
    struct Of<B> {
        desc: CustomOpIr,
        found: Found,
        _b: core::marker::PhantomData<B>,
    }
    impl<B1: FusionBackend + BufferOf> Operation<B1::FusionRuntime> for Of<B1> {
        fn execute(&self, handles: &mut HandleContainer<<B1::FusionRuntime as FusionRuntime>::FusionHandle>) {
            let ([x], [out]) = self.desc.as_fixed();
            let y = B1::buffer_of(handles.get_int_tensor::<B1>(x), self.found.clone());
            handles.register_int_tensor::<B1>(&out.id, y);
        }
    }

    impl<B: FusionBackend + BufferOf> BufferOf for Fusion<B> {
        fn buffer_of(x: IntTensor<Self>, found: Found) -> IntTensor<Self> {
            let client = x.client.clone();
            let o = TensorIr::uninit(client.create_empty_handle(), x.shape.clone(), DType::I32);
            let desc = CustomOpIr::new("mummu_buffer_of", &[x.into_ir()], &[o]);
            client.register(StreamId::current(), OperationIr::Custom(desc.clone()), Of::<B> { desc, found, _b: core::marker::PhantomData }).output()
        }
    }
}
