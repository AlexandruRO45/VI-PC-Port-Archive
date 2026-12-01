module fox_bc7_residual
    use, intrinsic :: iso_c_binding, only: c_int32_t, c_int64_t
    implicit none
contains
    function reconstruct(count, base, encoded, precision, output) &
            bind(C, name="fox_bc7_residual_fortran") result(status)
        integer(c_int32_t), value :: count
        integer(c_int32_t), intent(in) :: base(*), encoded(*), precision(*)
        integer(c_int32_t), intent(inout) :: output(*)
        integer(c_int32_t) :: status, symbol, residual, shift, endpoint

        integer(c_int64_t) :: i

        status = 1
        if (count < 0) return
        do i = 1, count
            if (precision(i) < 0 .or. precision(i) > 16) return
        end do

        do i = 1, count
            symbol = iand(encoded(i), 255_c_int32_t)
            residual = ishft(symbol, -1)
            if (btest(symbol, 0)) residual = -residual - 1
            shift = 16 - precision(i)
            endpoint = iand(iand(base(i), 65535_c_int32_t), ishft(65535_c_int32_t, shift))
            output(i) = iand(endpoint + residual * ishft(1_c_int32_t, shift), 65535_c_int32_t)
        end do
        status = 0
    end function reconstruct
end module fox_bc7_residual
